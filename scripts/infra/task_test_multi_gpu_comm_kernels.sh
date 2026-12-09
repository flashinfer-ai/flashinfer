#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISABLE_SANITY_TEST=true
# Preserve cluster-specific MPI arguments; self-managed tests use plain pytest.
export UNIT_TEST_MPI_PREFIX="${UNIT_TEST_MPI_PREFIX:-${PYTEST_COMMAND_PREFIX:-mpirun}}"
unset PYTEST_COMMAND_PREFIX
source "${SCRIPT_DIR}/test_utils.sh"

# Distributed suites are selected by their gpu_resources declarations, including
# tests/comm/test_dcp_lse_reduce.py (four ranks launched with torchrun).

# These suites run a qualification command rather than an ordinary pytest group.
MEGAMOE_BI_TEST_FILES="tests/moe_ep/test_bf16_megamoe_batch_invariant.py tests/moe_ep/test_nvfp4_megamoe_batch_invariant.py tests/moe_ep/test_mxfp4_megamoe_batch_invariant.py tests/moe_ep/test_mxfp8_megamoe_batch_invariant.py tests/moe_ep/test_a16_megamoe_batch_invariant.py tests/moe_ep/test_megamoe_quantized_tiles_batch_invariant.py tests/moe_ep/test_megamoe_numerical_variants.py tests/moe_ep/test_blackwell_bi_outer_autoconfig.py"
: "${MEGAMOE_BI_WORLD_SIZE:=4}"


main() {
    test_status_begin
    parse_args "$@"
    print_test_mode_banner
    local scope="${TEST_PATH:-tests}" declared
    local -a paths=() native_args=()
    read -r -a paths <<< "$scope"
    if [ -n "${TEST_PATH:-}" ]; then
        # Compare resolved paths so absolute and relative scopes select the same qualifier.
        MEGAMOE_BI_TEST_FILES=$(python - "$MEGAMOE_BI_TEST_FILES" "${paths[@]}" <<'PYTHON'
from pathlib import Path
import sys
scopes = [Path(value).resolve() for value in sys.argv[2:]]
for value in sys.argv[1].split():
    path = Path(value).resolve()
    if any(scope == path or scope in path.parents for scope in scopes):
        print(value)
PYTHON
        )
    else
        MEGAMOE_BI_TEST_FILES=""
    fi
    local -a bi_families=() bi_command=()
    local bi_file family
    for bi_file in $MEGAMOE_BI_TEST_FILES; do
        if [[ "$bi_file" == *test_blackwell_bi_outer_autoconfig.py ]]; then
            for family in bf16 nvfp4 a16; do
                [[ " ${bi_families[*]} " == *" $family "* ]] || bi_families+=("$family")
            done
            continue
        fi
        if [[ "$bi_file" == *test_megamoe_numerical_variants.py ]]; then
            for family in bf16 nvfp4 mxfp4 mxfp8; do
                [[ " ${bi_families[*]} " == *" $family "* ]] || bi_families+=("$family")
            done
            continue
        fi
        if [[ "$bi_file" == *test_megamoe_quantized_tiles_batch_invariant.py ]]; then
            for family in nvfp4 mxfp4 mxfp8; do
                [[ " ${bi_families[*]} " == *" $family "* ]] || bi_families+=("$family")
            done
            continue
        fi
        family=${bi_file#tests/moe_ep/test_}
        family=${family%_megamoe_batch_invariant.py}
        [[ " ${bi_families[*]} " == *" $family "* ]] || bi_families+=("$family")
    done

    # Explicit BI scopes belong to the strict family qualifier. Do not execute
    # their newly declared items again through the native runner.
    local -a exclusions=()
    for bi_file in $MEGAMOE_BI_TEST_FILES; do
        exclusions+=(--exclude-test-path "$bi_file")
    done
    declared=$(python -m scripts.infra.test_sharding.discovery --nodes 1 "${exclusions[@]}" "${paths[@]}")
    if [ -n "$declared" ]; then
        native_args=(--gpu-mode multi --workers 1 --test-path "${paths[@]}" "${exclusions[@]}" --junit-dir "${JUNIT_DIR}/multi-gpu")
        if [ "$DRY_RUN" = true ]; then
            native_args+=(--dry-run)
            bash "${SCRIPT_DIR}/task_run_unit_tests.sh" "${native_args[@]}"
        else
            local receipt status=0
            receipt=$(test_status_start)
            # Keep the historical wrapper receipt contract for older CI consumers.
            UNIT_TEST_GPU_MODE=multi bash "${SCRIPT_DIR}/task_run_unit_tests.sh" "${native_args[@]}" || status=$?
            if [ -n "${UNIT_TEST_RUN_STATUS_DIR:-}" ]; then
                python "${SCRIPT_DIR}/test_run_status.py" --directory "$UNIT_TEST_RUN_STATUS_DIR" native --receipt "$receipt" --status "$status" --summary "${JUNIT_DIR}/multi-gpu/run-summary.json"
            fi
            test_status_finish "$receipt" "$status"
            [ "$status" -eq 0 ] || EXIT_CODE=1
        fi
    else
        echo "No gpu_resources declarations overlap TEST_PATH=$scope"
    fi
    if [ "${#bi_families[@]}" -gt 0 ]; then
        bi_command=("${PYTHON:-python}" tests/moe_ep/qualify_batch_invariant.py
            --suite multi --families "${bi_families[@]}"
            --world-size "${MEGAMOE_BI_WORLD_SIZE}" --output-dir "${JUNIT_DIR}/megamoe-bi")
        if [ "$DRY_RUN" != true ]; then
            source "${SCRIPT_DIR}/setup_test_env.sh"
            install_and_verify
        fi
        echo "MegaMoE BI qualification (physical EP${MEGAMOE_BI_WORLD_SIZE}): ${bi_families[*]}"
        if [ "$DRY_RUN" == "true" ]; then
            "${bi_command[@]}" --plan
        else
            local bi_status=0 bi_receipt
            bi_receipt=$(test_status_start)
            TOTAL_TESTS=$((TOTAL_TESTS + 1))
            "${bi_command[@]}" || bi_status=$?
            if [ "$bi_status" -eq 0 ]; then
                PASSED_TESTS=$((PASSED_TESTS + 1))
            else
                record_failed_test "MegaMoE BI qualification"
                EXIT_CODE=1
            fi
            test_status_finish "${bi_receipt}" "${bi_status}"
        fi
    fi

    test_status_complete "$EXIT_CODE"
    return "$EXIT_CODE"
}

main "$@"
