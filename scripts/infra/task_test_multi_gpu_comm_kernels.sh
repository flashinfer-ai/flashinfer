#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISABLE_SANITY_TEST=true
# Preserve cluster-specific MPI arguments; self-managed tests use plain pytest.
export UNIT_TEST_MPI_PREFIX="${UNIT_TEST_MPI_PREFIX:-${PYTEST_COMMAND_PREFIX:-mpirun}}"
unset PYTEST_COMMAND_PREFIX
source "${SCRIPT_DIR}/test_utils.sh"

main() {
    test_status_begin
    parse_args "$@"
    print_test_mode_banner
    local scope="${TEST_PATH:-tests}" declared
    local -a paths=() native_args=()
    read -r -a paths <<< "$scope"
    declared=$(python -m scripts.infra.test_sharding.discovery --nodes 1 "${paths[@]}")
    if [ -n "$declared" ]; then
        native_args=(--gpu-mode multi --workers 1 --test-path "${paths[@]}" --junit-dir "${JUNIT_DIR}/multi-gpu")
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

    test_status_complete "$EXIT_CODE"
    return "$EXIT_CODE"
}

main "$@"
