"""CPU-only tests for the bot-response merge gate; never execute PR code."""

import contextlib
import copy
import io
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/infra/pr_checks"))
sys.path.insert(0, str(ROOT / "tests/infra/test_sharding"))
import check_bot_run_request as gate
import test_ai_test_scope as fixtures
from test_ai_test_scope import target


def comment(body, bot=False, ident=1):
    return {
        "id": ident,
        "body": body,
        "user": {
            "login": "flashinfer-bot" if bot else "contributor",
            "id": 236526959 if bot else 12,
        },
        "html_url": f"https://github.com/flashinfer-ai/flashinfer/pull/42#issuecomment-{ident}",
    }


ACK = "GitLab MR [!3051](https://nv/flashinfer/-/merge_requests/3051) has been created, and the CI pipeline [#84885886](https://nv/flashinfer-ci/-/pipelines/84885886) is currently running. I'll report back once the pipeline job completes."
ADVICE = "**AI found no pytest-applicable behavior change** (PR head `3ac003a01b20`):\n\nNo CI pipeline was started. Review the AI decision and test coverage.\nChoose test paths with `/bot run tests/<dir-or-file>` after review."


def analysis(kind="gpu_required", targets=None):
    return {
        "classification": kind,
        "reason": "Changed backend dispatch"
        if kind == "gpu_required"
        else "Pure CPU helper",
        "evidence_paths": ["flashinfer/rope.py"],
        "case_gap": "No corresponding case selected",
        "targets": targets or [],
    }


class GateTests(unittest.TestCase):
    def test_command_whitespace_and_arbitrary_args(self):
        for body in [
            "/bot run",
            "/bot  run xxx test",
            "/BOT\trun tests/a.py tests/b.py",
            "/bot run all",
        ]:
            self.assertTrue(gate.is_run_command(body), body)
        for body in [
            "/bot runner",
            "Use /bot run",
            "> /bot run",
            "```\n/bot run\n```",
            "`/bot run`",
            "@flashinfer-bot run",
        ]:
            self.assertFalse(gate.is_run_command(body), body)

    def test_existing_replies_skip_analysis_including_old_sha(self):
        for reply in [
            "**Warning**: Failed to sync latest changes. Please try again.",
            "**Error**: Failed to update branch. Please check logs.",
            "The PR head or base changed before CI launch. No pipeline was started. Retry `/bot run`.",
            ACK,
            ADVICE,
            "Invalid `/bot run` path(s): xxx",
            "@user is not authorized to trigger this CI job.",
            "**Mirroring Failed**\n\nFailed to mirror PR to GitLab. Check logs for details.",
        ]:
            analyze = Mock(side_effect=AssertionError("Should skip the LLM"))
            result = gate.evaluate(
                [comment("/bot run"), comment(reply, True, 2)], analyze
            )
            self.assertEqual("success", result.conclusion, reply)
            self.assertEqual("bot_response_found", result.reason)
            self.assertIn("issuecomment-2", result.summary)
            analyze.assert_not_called()

    def test_scope_notes_and_stacked_pr_advice_are_valid_responses(self):
        for body in [
            "**Test scope**\nSelected paths and cost\n\n---\n\n" + ACK,
            "**Stacked PR** (2 of 3)\n\n" + ADVICE,
            ADVICE.replace("AI found", "AI-suggested"),
        ]:
            self.assertTrue(gate.is_bot_response(comment(body, True)), body)

    def test_unrelated_forged_and_public_notes_do_not_bypass(self):
        forged = comment(ACK, True)
        forged["user"]["id"] = 12
        for reply in [
            comment(ACK),
            forged,
            comment("Documentation check complete", True),
            comment(ADVICE.replace("/bot run", "@flashinfer-bot run"), True),
            comment("> " + ACK, True),
            comment("```\n" + ACK + "\n```", True),
            comment(ADVICE + "\n<!-- flashinfer-bot:ci-bot-commands-note -->", True),
        ]:
            result = gate.evaluate([comment("/bot run"), reply], lambda: analysis())
            self.assertEqual("failure", result.conclusion)

    def test_actual_public_scope_note_is_not_an_internal_response(self):
        from ai_test_scope import TargetSelection

        public_note = TargetSelection(
            [], outcome="no_pytest_change", reason="Only documentation changed"
        ).note("a" * 40)
        self.assertIn("@flashinfer-bot run all", public_note)
        self.assertFalse(gate.is_bot_response(comment(public_note, True)))
        # Internal src/pytest_targets.py uses /bot run (verified against service source).
        self.assertTrue(
            gate.is_bot_response(
                comment(ADVICE + "\nUse `/bot run all` for the full suite.", True)
            )
        )

    def test_gpu_with_no_selected_case_still_fails(self):
        result = gate.evaluate([], lambda: analysis())
        self.assertEqual("command_missing", result.reason)
        self.assertIn("No corresponding case selected", result.summary)

    def test_waiting_message_changes_after_command(self):
        result = gate.evaluate([comment("/bot  run xxx test")], lambda: analysis())
        self.assertEqual("failure", result.conclusion)
        self.assertEqual("waiting_for_bot", result.reason)
        self.assertIn("issuecomment-1", result.summary)
        self.assertIn("Waiting", result.title)

    def test_exempt_classifications_pass_without_reply(self):
        for kind in ["cpu_only", "docs_only", "benchmark_only", "experimental_only"]:
            self.assertEqual(
                "success", gate.evaluate([], lambda k=kind: analysis(k)).conclusion
            )

    def test_unknown_and_api_model_errors_fail_without_claiming_gpu(self):
        result = gate.evaluate([], lambda: analysis("unknown"))
        self.assertEqual("failure", result.conclusion)
        self.assertIn("Unable", result.title)
        result = gate.evaluate(
            [],
            Mock(side_effect=gate.TargetSelectionError("Inference request timed out")),
        )
        self.assertEqual("failure", result.conclusion)
        self.assertIn("timed out", result.summary)

    def test_deleted_reply_recomputes_and_new_head_cpu_pass_is_not_permanent(self):
        self.assertEqual(
            "success",
            gate.evaluate(
                [comment("/bot run"), comment(ACK, True, 2)], Mock()
            ).conclusion,
        )
        self.assertEqual(
            "failure",
            gate.evaluate([comment("/bot run")], lambda: analysis()).conclusion,
        )
        self.assertEqual(
            "success", gate.evaluate([], lambda: analysis("cpu_only")).conclusion
        )
        self.assertEqual("failure", gate.evaluate([], lambda: analysis()).conclusion)


class ImpactTests(unittest.TestCase):
    def setUp(self):
        # Reuse the existing selection fixture to verify the opt-in analysis
        # inspects exactly the same pinned sources and added tests.
        self.fixture = fixtures.PytestTargetSelectorTests()
        self.fixture.setUp()

    def select(self, impact, outcome="needs_maintainer", targets=None):
        f = self.fixture
        f.inference.outputs[1] = {
            "outcome": outcome,
            "targets": targets or [],
            "reason": "No corresponding case found",
            "gpu_impact": impact,
        }
        from test_ai_test_scope import PR

        return f.selector.select(PR, include_gpu_impact=True)

    def test_gpu_is_independent_from_missing_selection(self):
        result = self.select(analysis())
        self.assertEqual([], result.paths)
        self.assertEqual("gpu_required", result.gpu_impact["classification"])

    def test_impact_prompt_distinguishes_host_build_from_device_behavior(self):
        self.select(analysis("cpu_only"))
        prompt = " ".join(self.fixture.inference.calls[1][1].split())
        self.assertIn("CUDA compilation can run entirely on the host", prompt)
        self.assertIn("host-only CI orchestration", prompt)
        self.assertIn("a CPU runner does not justify an exemption", prompt)
        self.assertIn("Never use one inspected file to mask another unverified", prompt)

    def test_cpu_and_docs_exemptions_require_inspected_diff_evidence(self):
        for kind in ["cpu_only", "docs_only"]:
            self.setUp()
            self.assertEqual(
                kind, self.select(analysis(kind)).gpu_impact["classification"]
            )
        # Missing patch on a modified non-exempt file cannot establish an exemption.
        self.setUp()
        self.fixture.github.get_pr_files.return_value[0]["patch"] = None
        result = self.select(analysis("cpu_only"))
        self.assertEqual("unknown", result.gpu_impact["classification"])
        self.assertIn("flashinfer/rope.py", result.gpu_impact["reason"])

    def test_one_inspected_file_cannot_mask_another_unverified_file_for_exemption(self):
        # PR #10296 pattern: two non-exempt files (implementation + test).
        f = self.fixture
        f.github.get_pr_files.return_value = [
            {
                "filename": "flashinfer/quantization/fp4_quantization.py",
                "status": "modified",
                "patch": "+# reshape 1D flattened scales in CPU fallback",
            },
            {
                "filename": "tests/quantization/test_nvfp4_dequantize.py",
                "status": "modified",
                "patch": None,
            },
        ]
        result = self.select(
            {
                **analysis("cpu_only"),
                "evidence_paths": ["flashinfer/quantization/fp4_quantization.py"],
            }
        )
        self.assertEqual("unknown", result.gpu_impact["classification"])
        self.assertIn(
            "tests/quantization/test_nvfp4_dequantize.py", result.gpu_impact["reason"]
        )

    def test_pr_10296_cpu_fallback_exempts_when_both_files_have_inspected_diffs(self):
        f = self.fixture
        f.github.get_pr_files.return_value = [
            {
                "filename": "flashinfer/quantization/fp4_quantization.py",
                "status": "modified",
                "patch": "+# reshape 1D flattened scales in CPU fallback",
            },
            {
                "filename": "tests/quantization/test_nvfp4_dequantize.py",
                "status": "modified",
                "patch": "+def test_cpu_fp4_dequant_1d_scales(): ...",
            },
        ]
        result = self.select(
            {
                **analysis("cpu_only"),
                "reason": "Only modifies CPU FP4 dequant fallback and its CPU test.",
                "evidence_paths": [
                    "flashinfer/quantization/fp4_quantization.py",
                    "tests/quantization/test_nvfp4_dequantize.py",
                ],
            }
        )
        self.assertEqual("cpu_only", result.gpu_impact["classification"])

    def test_pr_10277_zero_content_renames_allow_experimental_exemption(self):
        from bot_run_rules import classify_deterministic

        rename_names = (
            "grouped_q.cuh",
            "kext_pack16.cuh",
            "kext_pack8.cuh",
            "kext_utils.cuh",
            "quant_utils.cuh",
            "quantize.cuh",
        )
        changed = [
            {
                "filename": "csrc/experimental/resserve/grouped_q.cu",
                "previous_filename": "csrc/resserve_grouped_q.cu",
                "status": "renamed",
                "patch": '-#include "flashinfer/experimental/resserve/grouped_q.cuh"\n+#include "grouped_q.cuh"',
            },
            *(
                {
                    "filename": f"csrc/experimental/resserve/{name}",
                    "previous_filename": f"include/flashinfer/experimental/resserve/{name}",
                    "status": "renamed",
                    "patch": None,
                }
                for name in rename_names
            ),
            {
                "filename": "flashinfer/experimental/resserve_mext/quantization.py",
                "status": "modified",
                "patch": "+# updated experimental source path",
            },
            {
                "filename": "tests/experimental/test_resserve_mext.py",
                "status": "modified",
                "patch": "+# updated experimental test",
            },
        ]
        # Deterministic rules route cross-tree experimental moves to LLM.
        self.assertIsNone(classify_deterministic(changed, len(changed)))

        metadata = {
            (
                "renamed",
                f"include/flashinfer/experimental/resserve/{name}",
                f"csrc/experimental/resserve/{name}",
            ): (
                f"rename from include/flashinfer/experimental/resserve/{name}\n"
                f"rename to csrc/experimental/resserve/{name}\n"
                "(no content changes)"
            )
            for name in rename_names
        }
        self.fixture.github.get_pr_files.return_value = copy.deepcopy(changed)
        self.fixture.github.get_metadata_patches.return_value = metadata
        result = self.select(
            {
                **analysis("experimental_only"),
                "reason": "Moves experimental resserve sources/headers only; stable GPU paths untouched.",
                "evidence_paths": [
                    "csrc/experimental/resserve/grouped_q.cu",
                    "csrc/experimental/resserve/grouped_q.cuh",
                ],
            }
        )
        self.assertEqual("experimental_only", result.gpu_impact["classification"])
        self.assertNotIn("missing_patch_paths", result.gpu_impact)

        # Missing metadata patch (e.g. modified binary rename) still fails closed to unknown.
        self.setUp()
        partial_metadata = dict(metadata)
        partial_metadata.pop(
            (
                "renamed",
                "include/flashinfer/experimental/resserve/grouped_q.cuh",
                "csrc/experimental/resserve/grouped_q.cuh",
            )
        )
        self.fixture.github.get_pr_files.return_value = copy.deepcopy(changed)
        self.fixture.github.get_metadata_patches.return_value = partial_metadata
        downgraded = self.select(
            {
                **analysis("experimental_only"),
                "evidence_paths": ["csrc/experimental/resserve/grouped_q.cu"],
            }
        )
        self.assertEqual("unknown", downgraded.gpu_impact["classification"])
        self.assertIn(
            "csrc/experimental/resserve/grouped_q.cuh", downgraded.gpu_impact["reason"]
        )

    def test_impact_rejects_invented_evidence_and_missing_schema(self):
        for value in [
            {},
            {**analysis(), "evidence_paths": ["invented.py"]},
            {**analysis(), "classification": "safe"},
        ]:
            self.setUp()
            with self.assertRaises(gate.TargetSelectionError):
                self.select(value)

    def test_experimental_opt_in_outside_experimental_tree(self):
        result = self.select(
            {
                **analysis("experimental_only"),
                "reason": "Adds an explicit opt-in entry point; default dispatch is unchanged.",
            }
        )
        self.assertEqual("experimental_only", result.gpu_impact["classification"])
        verdict = gate.evaluate([], lambda: result.gpu_impact)
        self.assertEqual(
            ("success", "experimental_only"), (verdict.conclusion, verdict.reason)
        )

    def test_experimental_opt_in_needs_inspected_core_diff(self):
        self.fixture.github.get_pr_files.return_value[0]["patch"] = None
        result = self.select(analysis("experimental_only"))
        self.assertEqual("unknown", result.gpu_impact["classification"])
        self.assertIn("flashinfer/rope.py", result.gpu_impact["reason"])

    def test_experimental_opt_in_does_not_require_every_outside_diff_as_a_citation(
        self,
    ):
        f = self.fixture
        f.github.get_pr_files.return_value.append(
            {
                "filename": "examples/try_opt_in.py",
                "status": "added",
                "patch": "+from flashinfer.rope import experimental_rope",
            }
        )
        result = self.select(analysis("experimental_only"))
        self.assertEqual("experimental_only", result.gpu_impact["classification"])
        self.assertEqual(["flashinfer/rope.py"], result.gpu_impact["evidence_paths"])

    def test_experimental_opt_in_can_cite_full_source_of_added_file(self):
        changed = self.fixture.github.get_pr_files.return_value[0]
        changed.update(status="added", patch=None)
        result = self.select(analysis("experimental_only"))
        self.assertIn(
            changed["filename"], self.fixture.inference.calls[0][0]["source_files"]
        )
        first_blob = self.fixture.github.get_repository_blob.call_args_list[0].args[1]
        self.assertEqual("blob:" + changed["filename"], first_blob)
        self.assertEqual("experimental_only", result.gpu_impact["classification"])

    def test_selected_cpu_tests_do_not_override_gpu_impact(self):
        result = self.select(analysis(), "selected", [target()])
        self.assertEqual("gpu_required", result.gpu_impact["classification"])
        self.assertEqual(1, len(result.paths))

    def test_gate_keeps_valid_targets_when_other_targets_are_invalid(self):
        result = self.select(
            analysis(), "selected", [target("tests/missing.py"), target()]
        )
        self.assertEqual([target()["path"]], result.paths)
        self.assertEqual("gpu_required", result.gpu_impact["classification"])
        summary = gate.evaluate([], lambda: result.gpu_impact).summary
        self.assertIn("Warnings", summary)
        self.assertIn("tests/missing.py", summary)

    def test_gate_keeps_impact_when_no_target_survives(self):
        result = self.select(analysis(), "selected", [target("tests/missing.py")])
        self.assertEqual([], result.paths)
        self.assertEqual("gpu_required", result.gpu_impact["classification"])
        self.assertTrue(result.gpu_impact["evidence_warnings"])

    def test_gate_can_classify_when_ci_routing_file_is_unavailable(self):
        self.fixture.selector.read_ci_file = Mock(side_effect=FileNotFoundError)
        result = self.select(analysis())
        self.assertEqual("gpu_required", result.gpu_impact["classification"])
        self.assertIn(
            ".github/workflows/pr-test.yml",
            " ".join(result.gpu_impact["evidence_warnings"]),
        )

    def test_gate_can_classify_when_dispatcher_is_unavailable(self):
        from ai_test_scope import TargetSelectionError

        read_ci = self.fixture.selector.read_ci_file
        path = ".github/workflows/pr-test-dispatch.yml"
        self.fixture.selector.read_ci_file = lambda name: (
            "" if name == path else read_ci(name)
        )
        with self.assertRaises(TargetSelectionError):
            self.fixture.selector.select(fixtures.PR)
        result = self.select(analysis())
        self.assertEqual("gpu_required", result.gpu_impact["classification"])
        self.assertIn(path, " ".join(result.gpu_impact["evidence_warnings"]))

    def test_gate_can_classify_when_supplemental_blob_cannot_be_read(self):
        f = self.fixture
        path = "scripts/another_runner.sh"
        f.github.get_repository_tree.return_value["tree"].append(
            {"path": path, "sha": "runner", "mode": "100644", "type": "blob"}
        )
        read_blob = f.github.get_repository_blob.side_effect

        def read(repo, sha, limit):
            if sha == "runner":
                raise ValueError("Blob unavailable")
            return read_blob(repo, sha, limit)

        f.github.get_repository_blob.side_effect = read
        f.inference.outputs[0] = {"read_paths": [path]}
        result = self.select(analysis())
        self.assertEqual("gpu_required", result.gpu_impact["classification"])
        self.assertIn(path, " ".join(result.gpu_impact["evidence_warnings"]))
        self.assertEqual(
            "file could not be read",
            f.inference.calls[1][0]["unavailable_evidence"][path],
        )

    def test_added_gpu_test_is_inspected_before_the_model_request(self):
        f = self.fixture
        path = "tests/new/test_gpu.py"
        f.github.get_repository_tree.return_value["tree"].append(
            {"path": path, "sha": "new-test", "mode": "100644", "type": "blob"}
        )
        previous = f.github.get_repository_blob.side_effect
        f.github.get_repository_blob.side_effect = (
            lambda repo, sha, limit: "def test_cuda():\n assert launch_cuda()\n"
            if sha == "new-test"
            else previous(repo, sha, limit)
        )
        f.github.get_pr_files.return_value.append(
            {
                "filename": path,
                "status": "added",
                "patch": "+def test_cuda():\n+ assert launch_cuda()",
            }
        )
        result = self.select({**analysis(), "evidence_paths": [path]})
        self.assertEqual("gpu_required", result.gpu_impact["classification"])
        self.assertIn(path, f.inference.calls[0][0]["source_files"])
        self.assertIn("GPU", f.inference.calls[1][1])
        self.assertIn("independent", f.inference.calls[1][1])


class DeterministicRuleTests(unittest.TestCase):
    """Acceptance tests for narrow hard rules vs LLM routing."""

    @staticmethod
    def _mod(*paths):
        return [{"filename": p, "status": "modified"} for p in paths]

    @staticmethod
    def _rename(old, new):
        return {"filename": new, "previous_filename": old, "status": "renamed"}

    def test_exempt_paths_skip_llm(self):
        from bot_run_rules import classify_deterministic

        cases = (
            (
                "PR #10473 pure benchmark",
                self._mod(
                    "benchmarks/routines/attention.py",
                    "benchmarks/routines/flashinfer_benchmark_utils.py",
                ),
                "benchmark_only",
            ),
            ("tests/cpu only", self._mod("tests/cpu/test_utils.py"), "cpu_only"),
            (
                "mixed benchmarks + tests/cpu + docs",
                self._mod(
                    "benchmarks/bench_rope.py",
                    "tests/cpu/test_utils.py",
                    "docs/guide.rst",
                ),
                "cpu_only",
            ),
            (
                "csrc/README.md + experimental",
                self._mod("csrc/README.md", "flashinfer/experimental/foo.py"),
                "experimental_only",
            ),
            (
                "tests/cpu + benchmarks/*.cu",
                self._mod("tests/cpu/test_foo.py", "benchmarks/foo.cu"),
                "cpu_only",
            ),
        )
        for label, changed, expected in cases:
            with self.subTest(label):
                decision = classify_deterministic(changed, len(changed))
                self.assertIsNotNone(decision)
                self.assertEqual(expected, decision["classification"])

    def test_stable_cuda_cpp_requires_gpu_without_llm(self):
        from bot_run_rules import classify_deterministic

        cases = (
            (
                "PR #10550 stable CUDA/C++ headers",
                self._mod(
                    "csrc/fused_moe/moeTopKFuncs.cuh",
                    "csrc/tvm_ffi_utils.h",
                    "include/flashinfer/trtllm/fused_moe/RoutingKernelTopK.cuh",
                ),
                [
                    "csrc/fused_moe/moeTopKFuncs.cuh",
                    "csrc/tvm_ffi_utils.h",
                    "include/flashinfer/trtllm/fused_moe/RoutingKernelTopK.cuh",
                ],
            ),
            (
                "stable header + experimental",
                self._mod("csrc/tvm_ffi_utils.h", "flashinfer/experimental/foo.py"),
                ["csrc/tvm_ffi_utils.h"],
            ),
            (
                "stable-to-stable rename",
                [self._rename("csrc/foo.cu", "csrc/bar.cu")],
                ["csrc/bar.cu"],
            ),
            (
                "cross-tree rename + independent stable header",
                [
                    self._rename("csrc/foo.cu", "csrc/experimental/foo.cu"),
                    {"filename": "include/flashinfer/bar.cuh", "status": "modified"},
                ],
                ["include/flashinfer/bar.cuh"],
            ),
        )
        for label, changed, evidence in cases:
            with self.subTest(label):
                decision = classify_deterministic(changed, len(changed))
                self.assertIsNotNone(decision)
                self.assertEqual("gpu_required", decision["classification"])
                self.assertEqual(evidence, decision["evidence_paths"])

    def test_ambiguous_and_cross_tree_changes_route_to_llm(self):
        from bot_run_rules import classify_deterministic

        cases = (
            self._mod(
                "flashinfer/quantization/fp4_quantization.py",
                "tests/quantization/test_nvfp4_dequantize.py",
            ),
            *(
                self._mod(path)
                for path in (
                    "flashinfer/jit/attention/modules.py",
                    "flashinfer/aot.py",
                    ".github/workflows/pr-test.yml",
                    "scripts/infra/unit_test_runner.py",
                    "tests/attention/test_rope.py",
                    "flashinfer/rope.py",
                    "csrc/registry.json",
                    "3rdparty/cutlass",
                    "tests/support/fixture.hpp",
                    "csrc/experimental/foo.cu",
                    "include/flashinfer/experimental/foo.cuh",
                )
            ),
            [self._rename("csrc/foo.cu", "csrc/experimental/foo.cu")],
            [self._rename("csrc/kernel.cu", "flashinfer/experimental/kernel.cu")],
        )
        for changed in cases:
            with self.subTest(files=[c["filename"] for c in changed]):
                self.assertIsNone(classify_deterministic(changed, len(changed)))


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.pr = {
            "number": 42,
            "state": "open",
            "base": {"ref": "main"},
            "head": {"sha": "a" * 40},
            "changed_files": 1,
        }
        self.run_url = "https://github.com/upstream/flashinfer/actions/runs/99"
        self.client = Mock()
        self.client.deadline = time.monotonic() + 540
        self.client.get_pr_details.side_effect = lambda number: copy.deepcopy(self.pr)
        self.client.get_current_base_sha.return_value = "b" * 40
        self.client.comments.return_value = []
        self.client.latest_status.return_value = None
        self.client.shared_head.return_value = False
        self.client.run_url.return_value = self.run_url
        self.client.get_pr_files.return_value = [
            {"filename": "README.md", "status": "modified"}
        ]
        self.client.get_pr_files_at.side_effect = (
            lambda pr, base: self.client.get_pr_files(pr["number"])
        )
        self.client.python_sources_at.return_value = {}
        self.client.python_sources_at.side_effect = lambda *_: (
            item for item in self.client.python_sources_at.return_value.items()
        )

        self.publisher = gate.Client("upstream/flashinfer")
        self.publisher.get_current_base_sha = self.client.get_current_base_sha
        self.publisher.request = Mock(return_value={})
        self.client.set_status.side_effect = self.publisher.set_status

    def test_publication_base_read_error_completes_failed_status(self):
        self.client.get_current_base_sha.side_effect = [
            "b" * 40,
            gate.TargetSelectionError("Final base API failed"),
        ]
        result = gate.run_pr(self.client, 42)
        self.assertEqual(
            ("failure", "evidence_error"), (result.conclusion, result.reason)
        )
        self.assertIn("Final base API failed", result.summary)
        # First request: pending; second request: failure evidence_error fallback.
        self.assertEqual(2, self.publisher.request.call_count)
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])

    def test_failed_analysis_is_diagnosable_from_the_job_log(self):
        self.client.get_pr_files.return_value = [
            {"filename": "flashinfer/rope.py", "status": "modified"}
        ]
        impact = {
            **analysis("unknown"),
            "reason": "Inference Hub returned HTTP 503",
            "analysis_attempts": [
                {"effort": "default", "error": "Inference Hub returned HTTP 503"},
                {"effort": "minimal", "error": "Automatic target selection timed out"},
            ],
        }
        output = io.StringIO()
        with (
            patch.object(gate, "analyze_gpu_impact", return_value=impact),
            contextlib.redirect_stdout(output),
        ):
            result = gate.run_pr(self.client, 42)
        self.assertEqual(("failure", "unknown"), (result.conclusion, result.reason))
        self.assertIn("Inference Hub returned HTTP 503", output.getvalue())
        self.assertIn("Automatic target selection timed out", output.getvalue())
        self.assertIn("PR #42: unknown (failure)", output.getvalue())

    def test_diagnostic_redacts_credentials_and_cannot_emit_workflow_commands(self):
        self.client.get_pr_files.return_value = [
            {"filename": "flashinfer/rope.py", "status": "modified"}
        ]
        secret = "private-inference-credential"
        detail = secret + "\n::error::untrusted diagnostic " + "x" * 3000
        impact = {
            **analysis("unknown"),
            "reason": detail,
            "analysis_attempts": [{"effort": "default", "error": detail}],
        }
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"INFERENCE_API_KEY": secret}),
            patch.object(gate, "analyze_gpu_impact", return_value=impact),
            contextlib.redirect_stdout(output),
        ):
            gate.run_pr(self.client, 42)
        logged = output.getvalue()
        self.assertNotIn(secret, logged)
        self.assertNotIn("\n::error::", logged)
        self.assertLess(len(logged), 2400)
        self.assertIn("untrusted diagnostic", logged)

    def test_docs_fast_path_and_no_conversation_or_check_run_writes(self):
        with patch.object(
            gate, "PytestTargetSelector", side_effect=AssertionError("docs need no LLM")
        ):
            result = gate.run_pr(self.client, 42)
        self.assertEqual("docs_only", result.reason)
        endpoints = [call.args[0] for call in self.publisher.request.call_args_list]
        self.assertTrue(all("/statuses/" in ep for ep in endpoints))
        self.assertFalse(any("/check-runs" in ep for ep in endpoints))
        self.client.add_comment.assert_not_called()

    def test_historical_reply_skips_all_diff_and_model_calls(self):
        self.client.comments.return_value = [comment(ADVICE, True)]
        result = gate.run_pr(self.client, 42)
        self.assertEqual("bot_response_found", result.reason)
        self.client.get_pr_files.assert_not_called()

    def test_historical_reply_passes_when_base_lookup_is_unavailable(self):
        self.client.comments.return_value = [comment(ADVICE, True)]
        self.client.get_current_base_sha.side_effect = gate.TargetSelectionError(
            "Base API unavailable"
        )
        result = gate.run_pr(self.client, 42)
        self.assertEqual("bot_response_found", result.reason)
        self.client.get_current_base_sha.assert_not_called()
        self.assertEqual("success", self.publisher.request.call_args.args[2]["state"])

    def test_status_is_sole_gate_and_links_directly_to_actions_run_summary(self):
        result = gate.run_pr(self.client, 42)
        self.assertEqual("docs_only", result.reason)
        self.assertEqual(2, self.publisher.request.call_count)
        first, last = (call.args[2] for call in self.publisher.request.call_args_list)
        self.assertEqual("pending", first["state"])
        self.assertEqual(self.run_url, first["target_url"])
        self.assertEqual(
            (gate.STATUS_CONTEXT, "success", "Bot run not required", self.run_url),
            (last["context"], last["state"], last["description"], last["target_url"]),
        )

    def test_same_commit_lifecycle_missing_command_to_bot_reply_and_exit_codes(self):
        # 1. Missing /bot run on stable CUDA change -> failure status, exit 0.
        self.client.get_pr_files.return_value = [
            {"filename": "csrc/tvm_ffi_utils.h", "status": "modified"}
        ]
        with patch.object(gate, "Client", return_value=self.client):
            self.assertEqual(
                0, gate.main(["--repo", "upstream/flashinfer", "--pr", "42"])
            )
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])
        self.assertEqual(
            "Bot run required", self.publisher.request.call_args.args[2]["description"]
        )

        # 2. Contributor comments /bot run -> waiting_for_bot failure status, exit 0.
        self.client.comments.return_value = [comment("/bot run", False, 10)]
        with patch.object(gate, "Client", return_value=self.client):
            self.assertEqual(
                0, gate.main(["--repo", "upstream/flashinfer", "--pr", "42"])
            )
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])
        self.assertEqual(
            "Waiting for flashinfer-bot",
            self.publisher.request.call_args.args[2]["description"],
        )

        # 3. flashinfer-bot replies on same commit SHA -> status flips green, exit 0.
        self.client.comments.return_value = [
            comment("/bot run", False, 10),
            comment(ACK, True, 11),
        ]
        with patch.object(gate, "Client", return_value=self.client):
            self.assertEqual(
                0, gate.main(["--repo", "upstream/flashinfer", "--pr", "42"])
            )
        self.assertEqual("success", self.publisher.request.call_args.args[2]["state"])
        self.assertEqual(
            "Bot response found",
            self.publisher.request.call_args.args[2]["description"],
        )
        # Only commit statuses were ever written — never check runs.
        self.assertFalse(
            any(
                "/check-runs" in call.args[0]
                for call in self.publisher.request.call_args_list
            )
        )

    def test_status_publication_failure_fails_job_nonzero(self):
        self.publisher.request.side_effect = gate.TargetSelectionError(
            "Status POST failed"
        )
        with (
            patch.object(gate, "Client", return_value=self.client),
            self.assertRaises(gate.TargetSelectionError),
        ):
            gate.main(["--repo", "upstream/flashinfer", "--pr", "42"])

    def test_status_write_targets_head_with_bounded_description(self):
        client = gate.Client("upstream/flashinfer")
        client.request = Mock()
        client.set_status(self.pr, "failure", "x" * 200, "https://example/run")
        endpoint, method, data = client.request.call_args.args
        self.assertEqual(f"repos/upstream/flashinfer/statuses/{'a' * 40}", endpoint)
        self.assertEqual("POST", method)
        self.assertEqual(
            (gate.STATUS_CONTEXT, "failure", 140, "https://example/run"),
            (
                data["context"],
                data["state"],
                len(data["description"]),
                data["target_url"],
            ),
        )

    def test_read_failure_updates_status_as_failure_not_command_missing(self):
        self.client.comments.side_effect = gate.TargetSelectionError(
            "Comment API failed"
        )
        result = gate.run_pr(self.client, 42)
        self.assertEqual("evidence_error", result.reason)
        self.assertEqual("failure", result.conclusion)
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])

    def test_push_during_analysis_never_publishes_old_success(self):
        latest = {**self.pr, "head": {"sha": "c" * 40}}
        self.client.get_pr_details.side_effect = [self.pr, latest, latest, latest]
        result = gate.run_pr(self.client, 42)
        self.assertEqual("success", result.conclusion)
        non_pending = [
            (call.args[0], call.args[2]["state"])
            for call in self.publisher.request.call_args_list
            if call.args[2]["state"] != "pending"
        ]
        self.assertEqual(
            [
                (f"repos/upstream/flashinfer/statuses/{'a' * 40}", "failure"),
                (f"repos/upstream/flashinfer/statuses/{'c' * 40}", "success"),
            ],
            non_pending,
        )

    def test_main_advances_during_analysis_never_writes_stale_verdict_and_retries(self):
        # Attempt 0 captures base b*40, evaluates docs_only -> success, then main
        # advances to c*40 before status write; stale success must NOT be written.
        # Attempt 1 evaluates on c*40 -> main unchanged -> writes success.
        self.client.get_current_base_sha.side_effect = [
            "b" * 40,
            "c" * 40,
            "c" * 40,
            "c" * 40,
        ]
        result = gate.run_pr(self.client, 42)
        self.assertEqual("success", result.conclusion)
        non_pending = [
            (call.args[2]["state"], call.args[2]["description"])
            for call in self.publisher.request.call_args_list
            if call.args[2]["state"] != "pending"
        ]
        self.assertEqual(
            [
                ("failure", "PR changed during evaluation"),
                ("success", "Bot run not required"),
            ],
            non_pending,
        )

    def test_repeated_base_advance_finishes_failed_instead_of_hanging(self):
        self.client.get_current_base_sha.side_effect = [
            "b" * 40,
            "c" * 40,
            "c" * 40,
            "d" * 40,
        ]
        result = gate.run_pr(self.client, 42)
        self.assertEqual("failure", result.conclusion)
        self.assertEqual("stale_evaluation", result.reason)
        non_pending = [
            call.args[2]["state"]
            for call in self.publisher.request.call_args_list
            if call.args[2]["state"] != "pending"
        ]
        self.assertEqual(["failure", "failure"], non_pending)

    def test_base_read_failure_after_pending_completes_failure(self):
        self.client.get_current_base_sha.side_effect = gate.TargetSelectionError(
            "Base API failed"
        )
        result = gate.run_pr(self.client, 42)
        self.assertEqual("evidence_error", result.reason)
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])

    def test_failure_completion_has_independent_budget_after_evidence_deadline_expires(
        self,
    ):
        def expired(pr):
            self.client.deadline = time.monotonic() - 1
            raise gate.TargetSelectionError("Evidence deadline exceeded")

        self.client.get_current_base_sha.side_effect = expired
        observed_deadlines = []

        def record_status(pr, state, description, target_url=None, **kwargs):
            if state != "pending":
                observed_deadlines.append(self.client.deadline)
            return {}

        self.client.set_status.side_effect = record_status
        self.assertEqual("failure", gate.run_pr(self.client, 42).conclusion)
        self.assertEqual(1, len(observed_deadlines))
        self.assertGreater(observed_deadlines[0], time.monotonic())
        self.assertLess(self.client.deadline, time.monotonic())

    def test_final_read_failure_after_pending_completes_failure(self):
        self.client.get_pr_details.side_effect = [
            self.pr,
            gate.TargetSelectionError("Final PR API failed"),
        ]
        result = gate.run_pr(self.client, 42)
        self.assertEqual("evidence_error", result.reason)
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])

    def test_docs_fastpath_uses_captured_commit_files_even_after_head_aba(self):
        self.client.get_pr_files_at.side_effect = None
        self.client.get_pr_files_at.return_value = [
            {"filename": "flashinfer/rope.py", "status": "modified"}
        ]
        with patch.object(
            gate, "analyze_gpu_impact", return_value=analysis()
        ) as analyze:
            result = gate.run_pr(self.client, 42)
        self.assertEqual("command_missing", result.reason)
        self.client.get_pr_files_at.assert_called_once_with(self.pr, "b" * 40)
        self.client.get_pr_files.assert_not_called()
        pinned = analyze.call_args.args[0]
        self.client.get_current_base_sha.return_value = "c" * 40
        self.assertEqual("b" * 40, pinned.get_current_base_sha(self.pr))
        changed = pinned.get_pr_files(42)
        changed[0]["filename"] = "README.md"
        self.assertEqual("flashinfer/rope.py", pinned.get_pr_files(42)[0]["filename"])

    def test_commit_file_comparison_is_immutable_and_count_checked(self):
        client = gate.Client("upstream/flashinfer")
        client.request = Mock(
            return_value={
                "base_commit": {"sha": "b" * 40},
                "files": [{"filename": "README.md"}],
            }
        )
        self.assertEqual(
            "README.md", client.get_pr_files_at(self.pr, "b" * 40)[0]["filename"]
        )
        self.assertIn("b" * 40 + "..." + "a" * 40, client.request.call_args.args[0])
        client.request.return_value["base_commit"] = None
        with self.assertRaises(gate.TargetSelectionError):
            client.get_pr_files_at(self.pr, "b" * 40)
        client.request.return_value["base_commit"] = {"sha": "b" * 40}
        client.request.return_value["files"] = []
        with self.assertRaises(gate.TargetSelectionError):
            client.get_pr_files_at(self.pr, "b" * 40)

    def test_merged_source_metadata_patches_handles_zero_content_changes_only(self):
        import subprocess
        import tempfile
        from merged_source import MergedSource

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            env = {
                **os.environ,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "t@example.invalid",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "t@example.invalid",
            }

            def git(*args):
                return subprocess.run(
                    ["git", *args],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()

            git("init", "--quiet")
            (repo / "include/flashinfer/experimental/resserve").mkdir(parents=True)
            (repo / "scripts").mkdir()
            (repo / "flashinfer/old").mkdir(parents=True)
            (repo / "data").mkdir()
            (
                repo / "include/flashinfer/experimental/resserve/grouped_q.cuh"
            ).write_text("template <int N> struct Q {};\n")
            (repo / "scripts/run.sh").write_text("#!/bin/sh\necho hi\n")
            (repo / "flashinfer/old/__init__.py").write_bytes(b"")
            (repo / "flashinfer/rope.py").write_text("x = 1\n")
            (repo / "data/weights.bin").write_bytes(b"\x00\x01\x02\x03" * 20)
            (repo / "data/a.bin").write_bytes(b"\x00\x01\x02\x03" * 20)
            git("add", "-A")
            git("commit", "-q", "-m", "base")
            base_sha = git("rev-parse", "HEAD")

            # Zero-content changes: pure rename, mode-only change, empty add/delete.
            (repo / "csrc/experimental/resserve").mkdir(parents=True)
            git(
                "mv",
                "include/flashinfer/experimental/resserve/grouped_q.cuh",
                "csrc/experimental/resserve/grouped_q.cuh",
            )
            os.chmod(repo / "scripts/run.sh", 0o755)
            (repo / "flashinfer/new").mkdir(parents=True)
            (repo / "flashinfer/new/__init__.py").write_bytes(b"")
            (repo / "flashinfer/new/extra_empty.py").write_bytes(b"")
            git("rm", "-q", "flashinfer/old/__init__.py")
            # Content-bearing changes: text edit, binary edit, renamed+edited binary, new binary.
            (repo / "flashinfer/rope.py").write_text("x = 2\n")
            (repo / "data/weights.bin").write_bytes(b"\xff\x01\x02\x03" * 20)
            git("rm", "-q", "data/a.bin")
            (repo / "data/b.bin").write_bytes(
                b"\x00\x01\x02\x03" * 19 + b"\xff\xff\xff\xff"
            )
            (repo / "data/new.bin").write_bytes(b"\x00\xff")
            git("add", "-A")
            git("commit", "-q", "-m", "head")
            head_sha = git("rev-parse", "HEAD")

            # Verify -M100% works on a blobless repository (no blob objects needed).
            blobless = Path(tmp) / "blobless"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--bare",
                    "--filter=blob:none",
                    f"file://{repo}",
                    str(blobless),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            # Remove remote so any attempt to lazy-fetch blobs would fail immediately.
            subprocess.run(
                ["git", "-C", str(blobless), "remote", "remove", "origin"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )

            source = MergedSource.__new__(MergedSource)
            source.root = blobless
            source.env = env
            source.deadline = time.monotonic() + 30
            patches = source.metadata_patches(base_sha, head_sha)

        self.assertIn(
            (
                "renamed",
                "include/flashinfer/experimental/resserve/grouped_q.cuh",
                "csrc/experimental/resserve/grouped_q.cuh",
            ),
            patches,
        )
        self.assertIn(("modified", None, "scripts/run.sh"), patches)
        self.assertIn(("added", None, "flashinfer/new/__init__.py"), patches)
        self.assertIn(("added", None, "flashinfer/new/extra_empty.py"), patches)
        self.assertIn(("removed", None, "flashinfer/old/__init__.py"), patches)
        for path in (
            "flashinfer/rope.py",
            "data/weights.bin",
            "data/b.bin",
            "data/new.bin",
        ):
            self.assertFalse(any(key[2] == path for key in patches), path)
        self.assertIn(
            "github.get_metadata_patches.side_effect = with_source.metadata_patches",
            (ROOT / "scripts/infra/pr_checks/replay_ai_scope.py").read_text(),
        )

    def test_experimental_only_passes_and_shows_targeted_command(self):
        paths = (
            "flashinfer/experimental/feature/kernel.cu",
            "tests/experimental/test_new_gpu_kernel.py",
        )
        for path in paths:
            with self.subTest(path=path):
                self.client.get_pr_files.return_value = [{"filename": path}]
                with patch.object(gate, "analyze_gpu_impact") as analyze:
                    result = gate.run_pr(self.client, 42)
                self.assertEqual(
                    ("success", "experimental_only"), (result.conclusion, result.reason)
                )
                self.assertIn("/bot run tests/experimental/", result.summary)
                self.assertIn("run all", result.summary)
                self.assertNotIn("Declare the test scope", result.summary)
                analyze.assert_not_called()

    def test_python_documentation_takes_priority_over_experimental_paths(self):
        path = "flashinfer/experimental/a/feature.py"
        self.pr["changed_files"] = 2
        self.client.get_pr_files.return_value = [
            {"filename": path, "status": "modified"},
            {"filename": "README.md", "status": "modified"},
        ]
        self.client.python_sources_at.return_value = {
            path: (
                'def kernel():\n    """Old documentation."""\n    return launch()\n',
                'def kernel():\n    """New documentation."""\n    # Explain the launch.\n    return launch()\n',
            ),
        }
        with patch.object(gate, "analyze_gpu_impact") as analyze:
            result = gate.run_pr(self.client, 42)
        self.assertEqual(("success", "docs_only"), (result.conclusion, result.reason))
        analyze.assert_not_called()

    def test_python_code_or_directive_changes_are_not_documentation(self):
        path = "flashinfer/experimental/a/feature.py"
        self.client.get_pr_files.return_value = [
            {"filename": path, "status": "modified"},
        ]
        for after in ("launch(2)\n", "launch(1)  # type: ignore\n"):
            with self.subTest(after=after), patch.object(gate, "analyze_gpu_impact"):
                self.client.python_sources_at.return_value = {
                    path: ("launch(1)\n", after),
                }
                result = gate.run_pr(self.client, 42)
                self.assertEqual("experimental_only", result.reason)

    def test_experimental_with_documentation_also_passes_without_inference(self):
        self.pr["changed_files"] = 2
        self.client.get_pr_files.return_value = [
            {"filename": "README.md", "status": "modified"},
            {
                "filename": "flashinfer/experimental/feature/kernel.cu",
                "status": "added",
            },
        ]
        with patch.object(gate, "analyze_gpu_impact") as analyze:
            result = gate.run_pr(self.client, 42)
        self.assertEqual(
            ("success", "experimental_only"), (result.conclusion, result.reason)
        )
        analyze.assert_not_called()

    def test_rename_from_stable_into_experimental_requires_analysis(self):
        self.client.get_pr_files.return_value = [
            {
                "filename": "flashinfer/experimental/backend.py",
                "previous_filename": "flashinfer/backend.py",
                "status": "renamed",
            }
        ]
        with patch.object(
            gate, "analyze_gpu_impact", return_value=analysis()
        ) as analyze:
            result = gate.run_pr(self.client, 42)
        self.assertEqual(
            ("failure", "command_missing"), (result.conclusion, result.reason)
        )
        analyze.assert_called_once()

    def test_experimental_gpu_unknown_is_not_an_exemption(self):
        self.client.get_pr_files.return_value = [
            {"filename": "flashinfer/feature/backend.py"}
        ]
        with patch.object(gate, "analyze_gpu_impact", return_value=analysis("unknown")):
            result = gate.run_pr(self.client, 42)
        self.assertEqual(("failure", "unknown"), (result.conclusion, result.reason))

    def test_stable_cuda_with_experimental_change_requires_bot_without_llm(self):
        self.pr["changed_files"] = 2
        self.client.get_pr_files.return_value = [
            {"filename": "flashinfer/experimental/new.py"},
            {"filename": "csrc/stable_kernel.cu"},
        ]
        with patch.object(gate, "analyze_gpu_impact") as analyze:
            result = gate.run_pr(self.client, 42)
        self.assertEqual("command_missing", result.reason)
        analyze.assert_not_called()

    def test_analysis_timeout_restores_publication_budget(self):
        deadline = time.monotonic() + 540
        self.client.deadline = deadline
        self.client.get_pr_files.return_value = [{"filename": "flashinfer/rope.py"}]

        def timeout(*args, **kwargs):
            self.client.deadline = 0
            raise gate.TargetSelectionError("Inference deadline exceeded")

        selector = Mock()
        selector.timeout = 240
        selector.select.side_effect = timeout
        with patch.object(gate, "PytestTargetSelector", return_value=selector):
            result = gate.run_pr(self.client, 42)
        self.assertEqual(deadline, self.client.deadline)
        self.assertEqual("failure", result.conclusion)
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])

    def test_comment_pagination_and_no_partial_success(self):
        client = gate.Client("upstream/flashinfer")
        client.request = Mock(
            side_effect=[[comment("unrelated")] * 100, [comment(ACK, True)]]
        )
        self.assertEqual(101, len(client.comments(42)))
        self.assertIn("page=2", client.request.call_args.args[0])
        client.request = Mock(side_effect=gate.TargetSelectionError("API failure"))
        with self.assertRaises(gate.TargetSelectionError):
            client.comments(42)

    def test_documentation_rename_from_gpu_source_is_not_exempt(self):
        self.assertFalse(
            gate.docs_only(
                [{"filename": "docs/new.md", "previous_filename": "kernel.cu"}],
                1,
                Mock(side_effect=AssertionError("Unexpected source lookup")),
            )
        )
        self.assertFalse(gate.docs_only([{"filename": "docs/new.md"}], 2))
        self.assertFalse(gate.docs_only([{"filename": "docs/setup.py"}], 1))

    def test_workflow_trust_and_event_contract(self):
        trigger = (ROOT / ".github/workflows/bot-run-request-trigger.yml").read_text()
        source = (ROOT / ".github/workflows/bot-run-request-check.yml").read_text()

        self.assertIn("name: Bot Run Request Trigger", trigger)
        self.assertIn("pull_request:", trigger)
        self.assertNotIn("pull_request_target:", trigger)
        self.assertIn("permissions: {}", trigger)
        self.assertIn("github.event.changes.base.ref != null", trigger)
        self.assertNotIn("actions/checkout@", trigger)
        self.assertNotIn("INFERENCE_API_KEY", trigger)
        self.assertNotIn("statuses: write", trigger)

        self.assertNotIn("pull_request_target:", source)
        self.assertIn("workflow_run:", source)
        self.assertIn('workflows: ["Bot Run Request Trigger"]', source)
        self.assertIn("types: [created, edited, deleted]", source)
        self.assertIn("workflow_dispatch:", source)
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", source)
        self.assertIn("persist-credentials: false", source)
        self.assertIn("statuses: write", source)
        self.assertIn("pull-requests: read", source)
        self.assertIn(
            "group: bot-run-request-${{ github.repository }}-${{ needs.resolve-pr.outputs.pr_number }}",
            source,
        )
        self.assertNotIn("checks: write", source)
        self.assertNotIn("pull-requests: write", source)
        self.assertNotIn("github.event.pull_request.head", source)
        # Upstream lookup for fork PRs (not headOwner/headRepo).
        self.assertIn(
            "listPullRequestsAssociatedWithCommit({\n                owner,\n                repo,",
            source,
        )
        self.assertNotIn("owner: headOwner", source)
        # issue_comment filtering and event forwarding.
        self.assertIn("github.event.comment.user.id == 236526959", source)
        self.assertIn("contains(github.event.comment.body, '/bot')", source)
        self.assertIn("contains(github.event.changes.body.from, '/bot')", source)
        self.assertIn("--event-name", source)
        self.assertIn("--comment-action", source)
        self.assertIn("--comment-author-id", source)
        # Pre-checkout pending only for workflow_run; checkout-independent error fallback.
        pending_pos = source.index("Mark bot run request pending")
        checkout_pos = source.index("actions/checkout@")
        fallback_pos = source.index(
            "Fail bot run request gate if workflow execution failed"
        )
        self.assertLess(pending_pos, checkout_pos)
        self.assertIn(
            "github.event_name == 'workflow_run'", source[pending_pos:checkout_pos]
        )
        self.assertIn(
            "(failure() || cancelled()) && steps.publish.outcome != 'success'",
            source[fallback_pos:],
        )
        self.assertIn("comment_preserve_success", source[pending_pos:checkout_pos])
        self.assertIn("/statuses?per_page=100", source[pending_pos:checkout_pos])
        self.assertNotIn("Test request gate", source)

    def test_inline_fallback_preserves_success_on_comment_but_fails_closed_otherwise(
        self,
    ):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json as _json
        import re as _re
        import subprocess as _subprocess
        import tempfile as _tempfile
        import textwrap as _textwrap
        import threading as _threading

        source = (ROOT / ".github/workflows/bot-run-request-check.yml").read_text()
        pending_pos = source.index("Mark bot run request pending")
        checkout_pos = source.index("actions/checkout@")
        match = _re.search(
            r"python3 - <<'PYTHON'\n(.*?)\n[ \t]+PYTHON",
            source[pending_pos:checkout_pos],
            _re.DOTALL,
        )
        self.assertIsNotNone(match)
        inline_script = _textwrap.dedent(match.group(1))

        head_sha = "a" * 40
        pr_state = {
            "number": 42,
            "state": "open",
            "head": {"sha": head_sha},
            "base": {"ref": "main", "sha": "b" * 40},
        }
        statuses = [
            {
                "id": 10,
                "context": "Bot Run Request Check",
                "state": "success",
                "creator": {"login": "github-actions[bot]"},
            }
        ]
        next_id = [11]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send(self, code, payload):
                body = _json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/repos/org/repo/pulls/42":
                    self._send(200, pr_state)
                elif (
                    self.path
                    == f"/repos/org/repo/commits/{head_sha}/statuses?per_page=100"
                ):
                    self._send(200, list(reversed(statuses)))
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == f"/repos/org/repo/statuses/{head_sha}":
                    payload = _json.loads(
                        self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    )
                    statuses.append(
                        {
                            "id": next_id[0],
                            "creator": {"login": "github-actions[bot]"},
                            **payload,
                        }
                    )
                    next_id[0] += 1
                    self._send(201, payload)
                else:
                    self.send_response(404)
                    self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        _threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with _tempfile.TemporaryDirectory() as empty_dir:
                base_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k.lower()
                    not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
                }
                base_env.update(
                    {
                        "NO_PROXY": "127.0.0.1,localhost",
                        "GH_TOKEN": "test-token",
                        "GITHUB_API_URL": f"http://127.0.0.1:{server.server_address[1]}",
                        "GITHUB_SERVER_URL": "https://github.com",
                        "GITHUB_REPOSITORY": "org/repo",
                        "GITHUB_RUN_ID": "777",
                        "PR_NUMBER": "42",
                        "BOT_GATE_STATE": "error",
                        "BOT_GATE_DESCRIPTION": "Bot run request workflow did not complete",
                    }
                )

                def run_inline(extra_env):
                    _subprocess.run(
                        [sys.executable, "-c", inline_script],
                        cwd=empty_dir,
                        env={**base_env, **extra_env},
                        capture_output=True,
                        text=True,
                        check=True,
                    )

                # 1. Ordinary /bot comment failure must NOT overwrite existing success.
                run_inline(
                    {
                        "HEAD_SHA": "",
                        "EVENT_NAME": "issue_comment",
                        "COMMENT_ACTION": "created",
                        "COMMENT_AUTHOR_ID": "12",
                    }
                )
                self.assertEqual("success", statuses[-1]["state"])
                self.assertEqual(1, len(statuses))

                # 2. Bot deleting its reply and failing checkout MUST overwrite success with error.
                run_inline(
                    {
                        "HEAD_SHA": "",
                        "EVENT_NAME": "issue_comment",
                        "COMMENT_ACTION": "deleted",
                        "COMMENT_AUTHOR_ID": str(gate.BOT_ID),
                    }
                )
                self.assertEqual("error", statuses[-1]["state"])

                # 3. Historical success followed by newer pending must still converge to error on comment failure.
                statuses.append(
                    {
                        "id": next_id[0],
                        "context": "Bot Run Request Check",
                        "state": "pending",
                        "creator": {"login": "github-actions[bot]"},
                    }
                )
                next_id[0] += 1
                run_inline(
                    {
                        "HEAD_SHA": "",
                        "EVENT_NAME": "issue_comment",
                        "COMMENT_ACTION": "created",
                        "COMMENT_AUTHOR_ID": "12",
                    }
                )
                self.assertEqual("error", statuses[-1]["state"])

                # 4. workflow_run failure overwrites existing success with error.
                statuses.append(
                    {
                        "id": next_id[0],
                        "context": "Bot Run Request Check",
                        "state": "success",
                        "creator": {"login": "github-actions[bot]"},
                    }
                )
                next_id[0] += 1
                run_inline(
                    {
                        "HEAD_SHA": head_sha,
                        "EVENT_NAME": "workflow_run",
                        "COMMENT_ACTION": "",
                        "COMMENT_AUTHOR_ID": "",
                    }
                )
                self.assertEqual("error", statuses[-1]["state"])
        finally:
            server.shutdown()
            server.server_close()

    def test_issue_comment_fast_path_skips_pending_and_llm(self):
        # 1. Existing passing status is preserved with zero status writes and zero file/LLM reads.
        self.client.latest_status.return_value = {
            "id": 100,
            "state": "success",
            "description": "Bot run not required",
        }
        self.client.get_pr_files.side_effect = AssertionError(
            "Should not read diff on comment event with existing pass"
        )
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="created",
            comment_author_id=12,
        )
        self.assertEqual(
            ("success", "existing_status_preserved"), (result.conclusion, result.reason)
        )
        self.assertEqual(0, self.publisher.request.call_count)

        # 2. Contributor posts /bot run on a Bot run required head -> flips to Waiting without pending/LLM.
        self.client.latest_status.return_value = {
            "id": 101,
            "state": "failure",
            "description": "Bot run required",
        }
        self.client.comments.return_value = [comment("/bot run", False, 10)]
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="created",
            comment_author_id=12,
        )
        self.assertEqual(
            ("failure", "waiting_for_bot"), (result.conclusion, result.reason)
        )
        self.assertEqual(1, self.publisher.request.call_count)
        self.assertEqual(
            "Waiting for flashinfer-bot",
            self.publisher.request.call_args.args[2]["description"],
        )

        # 3. Contributor deletes /bot run -> flips back to Bot run required without pending/LLM.
        self.publisher.request.reset_mock()
        self.client.latest_status.return_value = {
            "id": 102,
            "state": "failure",
            "description": "Waiting for flashinfer-bot",
        }
        self.client.comments.return_value = []
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="deleted",
            comment_author_id=12,
        )
        self.assertEqual(
            ("failure", "command_missing"), (result.conclusion, result.reason)
        )
        self.assertEqual(1, self.publisher.request.call_count)
        self.assertEqual(
            "Bot run required", self.publisher.request.call_args.args[2]["description"]
        )

        # 4. flashinfer-bot replies -> flips directly to success without pending flicker.
        self.publisher.request.reset_mock()
        self.client.comments.return_value = [comment(ACK, True, 11)]
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="created",
            comment_author_id=gate.BOT_ID,
        )
        self.assertEqual(
            ("success", "bot_response_found"), (result.conclusion, result.reason)
        )
        self.assertEqual(1, self.publisher.request.call_count)
        self.assertEqual("success", self.publisher.request.call_args.args[2]["state"])

        # 5. Contributor posts /bot run on an Unable to determine GPU impact head ->
        # flips directly to Waiting without pending or LLM re-run.
        self.publisher.request.reset_mock()
        self.client.latest_status.return_value = {
            "id": 103,
            "state": "failure",
            "description": "Unable to determine GPU impact",
        }
        self.client.comments.return_value = [comment("/bot run", False, 12)]
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="created",
            comment_author_id=12,
        )
        self.assertEqual(
            ("failure", "waiting_for_bot"), (result.conclusion, result.reason)
        )
        self.assertEqual(1, self.publisher.request.call_count)
        self.assertEqual(
            "Waiting for flashinfer-bot",
            self.publisher.request.call_args.args[2]["description"],
        )

        # 6. Existing success on a shared head must still fail closed on comment events.
        self.publisher.request.reset_mock()
        self.client.latest_status.return_value = {
            "id": 104,
            "state": "success",
            "description": "Bot response found",
        }
        self.client.comments.return_value = [comment("/bot run", False, 13)]
        self.client.shared_head.return_value = True
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="created",
            comment_author_id=12,
        )
        self.assertEqual(("failure", "shared_head"), (result.conclusion, result.reason))
        self.assertEqual(1, self.publisher.request.call_count)
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])
        self.client.shared_head.return_value = False

    def test_latest_status_stops_on_first_matching_page(self):
        client = gate.Client("upstream/flashinfer")
        page1 = [
            {
                "id": 50,
                "context": gate.STATUS_CONTEXT,
                "state": "success",
                "description": "Bot run not required",
                "creator": {"login": "github-actions[bot]"},
            }
        ] + [
            {"id": i, "context": "other", "creator": {"login": "x"}} for i in range(99)
        ]
        client.request = Mock(
            side_effect=[page1, AssertionError("Should not request page 2")]
        )
        found = client.latest_status(self.pr)
        self.assertEqual(50, found["id"])
        self.assertEqual(1, client.request.call_count)

    def test_issue_comment_recomputes_when_bot_deletes_reply_or_status_missing(self):
        # Bot deleting its reply must NOT preserve the old success status.
        self.client.latest_status.return_value = {
            "id": 200,
            "state": "success",
            "description": "Bot run requested",
        }
        self.client.comments.return_value = [comment("/bot run", False, 10)]
        self.client.get_pr_files.return_value = [
            {"filename": "csrc/tvm_ffi_utils.h", "status": "modified"}
        ]
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="deleted",
            comment_author_id=gate.BOT_ID,
        )
        self.assertEqual(
            ("failure", "waiting_for_bot"), (result.conclusion, result.reason)
        )
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])

        # Missing prior status on a comment event falls back to full evaluation.
        self.publisher.request.reset_mock()
        self.client.latest_status.return_value = None
        self.client.comments.return_value = []
        self.client.get_pr_files.return_value = [
            {"filename": "README.md", "status": "modified"}
        ]
        result = gate.run_pr(
            self.client,
            42,
            event_name="issue_comment",
            comment_action="created",
            comment_author_id=12,
        )
        self.assertEqual(("success", "docs_only"), (result.conclusion, result.reason))
        self.assertEqual(2, self.publisher.request.call_count)

    def test_shared_head_fails_closed_pre_and_post_write(self):
        # Pre-write shared head blocks success.
        self.client.shared_head.return_value = True
        result = gate.run_pr(self.client, 42)
        self.assertEqual(("failure", "shared_head"), (result.conclusion, result.reason))
        self.assertEqual("failure", self.publisher.request.call_args.args[2]["state"])

        # Post-write repair catches a peer PR that appeared between preflight and write.
        self.publisher.request.reset_mock()
        self.client.shared_head.side_effect = [False, True]
        result = gate.run_pr(self.client, 42)
        self.assertEqual(("failure", "shared_head"), (result.conclusion, result.reason))
        states = [
            call.args[2]["state"] for call in self.publisher.request.call_args_list
        ]
        self.assertEqual(["pending", "success", "failure"], states)

    def test_deterministic_python_doc_only_not_fetched_twice(self):
        from bot_run_rules import classify_deterministic

        calls = []

        def fake_read(paths):
            requested = list(paths)
            calls.append(requested)
            return ((p, ("# old\nx = 1\n", "# new\nx = 1\n")) for p in requested)

        changed = [
            {"filename": "flashinfer/rope.py", "status": "modified"},
            {"filename": "flashinfer/experimental/foo.py", "status": "modified"},
        ]
        decision = classify_deterministic(changed, 2, fake_read)
        self.assertIsNotNone(decision)
        self.assertEqual("docs_only", decision["classification"])
        # flashinfer/rope.py is checked in py_doc_only first; the experimental
        # doc-priority check must only fetch flashinfer/experimental/foo.py.
        self.assertEqual(
            [["flashinfer/rope.py"], ["flashinfer/experimental/foo.py"]], calls
        )

    def test_non_exempt_item_prioritized_over_benchmarks_and_cpu_tests(self):
        from gpu_impact import is_non_exempt_item

        self.assertFalse(is_non_exempt_item({"filename": "docs/guide.md"}))
        self.assertFalse(is_non_exempt_item({"filename": "benchmarks/bench_moe.py"}))
        self.assertFalse(is_non_exempt_item({"filename": "tests/cpu/test_util.py"}))
        self.assertFalse(
            is_non_exempt_item({"filename": "flashinfer/experimental/a.py"})
        )
        self.assertTrue(is_non_exempt_item({"filename": "flashinfer/rope.py"}))
        self.assertTrue(
            is_non_exempt_item(
                {"filename": "docs/guide.md", "previous_filename": "flashinfer/rope.py"}
            )
        )


class RetryAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PytestTargetSelectorTests()
        self.fixture.setUp()
        self.fixture.github.deadline = time.monotonic() + 540

    def run_outputs(self, outputs):
        class Model(fixtures.FakeInference):
            reasoning_effort = None

            def __init__(self):
                super().__init__(outputs)
                self.efforts = []

            def complete(self, context, task):
                self.efforts.append(self.reasoning_effort)
                value = super().complete(context, task)
                if isinstance(value, Exception):
                    raise value
                return value

        model = Model()
        f = self.fixture
        result = gate.analyze_gpu_impact(f.github, fixtures.PR, f.read_ci, model)
        return result, model

    def selection(self, kind):
        return {
            "outcome": "needs_maintainer",
            "targets": [],
            "reason": "Scope advice",
            "gpu_impact": analysis(kind),
        }

    def test_known_cpu_or_gpu_does_not_retry(self):
        for kind in ("cpu_only", "gpu_required"):
            impact, model = self.run_outputs([{"read_paths": []}, self.selection(kind)])
            self.assertEqual(kind, impact["classification"])
            self.assertEqual([None, None], model.efforts)

    def test_failed_final_request_retries_minimal_with_same_evidence(self):
        impact, model = self.run_outputs(
            [
                {"read_paths": []},
                gate.TargetSelectionError("Incomplete JSON"),
                self.selection("gpu_required"),
            ]
        )
        self.assertEqual("gpu_required", impact["classification"])
        self.assertEqual([None, None, "minimal"], model.efforts)
        self.assertEqual(model.calls[1][0], model.calls[2][0])
        self.assertEqual("Incomplete JSON", impact["analysis_attempts"][0]["error"])

    def test_invalid_optional_evidence_does_not_interrupt_classification(self):
        impact, model = self.run_outputs(
            [
                {"read_paths": ["invented.py", None]},
                self.selection("cpu_only"),
            ]
        )
        self.assertEqual("cpu_only", impact["classification"])
        self.assertEqual([None, None], model.efforts)
        self.assertEqual(2, len(impact["evidence_warnings"]))

    def test_unknown_retries_once_and_requires_bot(self):
        impact, model = self.run_outputs(
            [{"read_paths": []}, self.selection("unknown"), self.selection("unknown")]
        )
        self.assertEqual("unknown", impact["classification"])
        self.assertEqual(2, len(impact["analysis_attempts"]))
        result = gate.evaluate([], lambda: impact)
        self.assertEqual("failure", result.conclusion)
        self.assertIn("/bot run", result.summary)
        self.assertNotIn("Rerun this check", result.summary)

    def test_missing_patch_blocks_exemption_for_modified_non_exempt_file(self):
        from gpu_impact import validate_impact

        context = {
            "source_files": {"utils.py": "host code"},
            "changed_files": [{"filename": "utils.py", "status": "modified"}],
            "ci_files": {},
            "unavailable_evidence": {},
            "omitted_evidence": {"changed_files": 0},
        }
        impact = validate_impact(
            {**analysis("cpu_only"), "evidence_paths": ["utils.py"]}, context
        )
        self.assertEqual("unknown", impact["classification"])
        self.assertEqual(["utils.py"], impact["missing_patch_paths"])
        self.assertIn(
            "Patch content unavailable", gate.evaluate([], lambda: impact).summary
        )

        # Added file with full source body CAN establish an exemption.
        added_context = {
            "source_files": {"utils.py": "host code"},
            "changed_files": [{"filename": "utils.py", "status": "added"}],
            "ci_files": {},
            "unavailable_evidence": {},
            "omitted_evidence": {"changed_files": 0},
        }
        added_impact = validate_impact(
            {**analysis("cpu_only"), "evidence_paths": ["utils.py"]}, added_context
        )
        self.assertEqual("cpu_only", added_impact["classification"])

        added_context["omitted_evidence"]["changed_files"] = 1
        self.assertEqual(
            "unknown",
            validate_impact(
                {**analysis("cpu_only"), "evidence_paths": ["utils.py"]}, added_context
            )["classification"],
        )

    def test_budget_omitted_filename_only_cannot_establish_exemption(self):
        from gpu_impact import validate_impact

        for path in ("docs/large.md", "tests/cpu/host_utils.py", "flashinfer/utils.py"):
            context = {
                "source_files": {},
                "changed_files": [{"filename": path, "patch_omitted": True}],
                "ci_files": {},
                "unavailable_evidence": {},
                "omitted_evidence": {"changed_files": 0},
            }
            impact = validate_impact(
                {**analysis("cpu_only"), "evidence_paths": [path]}, context
            )
            self.assertEqual("unknown", impact["classification"])
            self.assertEqual([path], impact["filename_only_evidence"])
            # gpu_required (fail-closed) still accepts filename-only evidence.
            gpu = validate_impact(
                {**analysis("gpu_required"), "evidence_paths": [path]}, context
            )
            self.assertEqual("gpu_required", gpu["classification"])

    def test_missing_patch_note_is_bounded_for_large_changes(self):
        from gpu_impact import validate_impact

        context = {
            "source_files": {"utils.py": "host code"},
            "changed_files": [
                {"filename": f"utils_{index}.py"} for index in range(100)
            ],
            "ci_files": {},
            "unavailable_evidence": {},
            "omitted_evidence": {"changed_files": 0},
        }
        impact = validate_impact(
            {**analysis("gpu_required"), "evidence_paths": ["utils.py"]}, context
        )
        self.assertEqual(30, len(impact["missing_patch_paths"]))
        self.assertEqual(100, impact["missing_patch_count"])
        self.assertIn("first 30 of 100", gate.evaluate([], lambda: impact).summary)

    def test_available_added_body_is_not_labeled_filename_only(self):
        from gpu_impact import validate_impact

        context = {
            "source_files": {"helper.py": "def host_only(): pass"},
            "changed_files": [
                {"filename": "helper.py", "status": "added", "patch_omitted": True}
            ],
            "ci_files": {},
            "unavailable_evidence": {},
            "omitted_evidence": {"changed_files": 0},
        }
        impact = validate_impact(
            {**analysis("cpu_only"), "evidence_paths": ["helper.py"]}, context
        )
        self.assertEqual("cpu_only", impact["classification"])
        self.assertNotIn("filename_only_evidence", impact)
        self.assertEqual(["helper.py"], impact["missing_patch_paths"])

    def test_evidence_cache_is_not_reused_for_changed_context(self):
        model = fixtures.FakeInference(
            [
                {"read_paths": ["first.py"]},
                self.selection("gpu_required"),
                {"read_paths": ["second.py"]},
            ]
        )
        wrapped = gate.RetryingImpactInference(model)
        from ai_test_scope import EVIDENCE_PROMPT

        wrapped.complete({"head": "first"}, EVIDENCE_PROMPT)
        wrapped.complete({"head": "first"}, "selection")
        wrapped.retry = True
        self.assertEqual(
            {"read_paths": ["second.py"]},
            wrapped.complete({"head": "second"}, EVIDENCE_PROMPT),
        )
        self.assertEqual(3, len(model.calls))


if __name__ == "__main__":
    unittest.main()
