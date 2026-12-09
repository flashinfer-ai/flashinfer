#!/bin/bash
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISABLE_SANITY_TEST=true
export FAIL_ON_DISTRIBUTED_SKIP=1
source "${SCRIPT_DIR}/test_utils.sh"
export JUNIT_DIR

main() {
    test_status_begin
    parse_args "$@"
    local -a paths=()
    read -r -a paths <<< "${TEST_PATH:-tests}"
    local declared
    # Select declared node counts, including DCP LSE reduce's nodes=(1, 4).
    # The existing Slurm launch supplies ranks; do not nest another torchrun.
    declared=$(python -m scripts.infra.test_sharding.discovery --nodes "${WORLD_SIZE:-4}" "${paths[@]}")
    if [ -z "$declared" ]; then
        echo "No multi-node declarations overlap TEST_PATH=${TEST_PATH:-tests}"
        test_status_complete 0
        return 0
    fi
    if [ "$DRY_RUN" = true ]; then
        python -m scripts.infra.test_sharding.multi_node --dry-run "${paths[@]}"
    else
        rm -f "${JUNIT_DIR}/run-summary.json" "${JUNIT_DIR}/multi-node.xml"
        source "${SCRIPT_DIR}/setup_test_env.sh"
        install_and_verify
        local receipt status=0
        receipt=$(test_status_start)
        python -m scripts.infra.test_sharding.multi_node "${paths[@]}" || status=$?
        if [ -n "${UNIT_TEST_RUN_STATUS_DIR:-}" ]; then
            python "${SCRIPT_DIR}/test_run_status.py" --directory "$UNIT_TEST_RUN_STATUS_DIR" native --receipt "$receipt" --status "$status" --summary "${JUNIT_DIR}/run-summary.json"
        fi
        test_status_finish "$receipt" "$status"
        [ "$status" -eq 0 ] || EXIT_CODE=1
    fi
    test_status_complete "$EXIT_CODE"
    return "$EXIT_CODE"
}
main "$@"
