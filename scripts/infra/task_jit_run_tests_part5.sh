#!/bin/bash

set -eo pipefail
set -x
: ${MAX_JOBS:=$(nproc)}
: ${CUDA_VISIBLE_DEVICES:=0}
: ${SKIP_INSTALL:=0}

source "$(dirname "${BASH_SOURCE[0]}")/setup_test_env.sh"
source "$(dirname "${BASH_SOURCE[0]}")/jit_test_logging.sh"

if [ "$SKIP_INSTALL" = "0" ]; then
  install_flashinfer_editable
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Separate processes release CUDA memory between files.
pytest -s tests/attention/test_batch_prefill_kernels.py -k 'nvfp4 and large_head_bf16'
pytest -s tests/utils/test_logits_processor.py
pytest -s tests/attention/test_block_sparse.py
pytest -s tests/attention/test_cake_vsa_planning.py
pytest -s tests/gdn/test_cake_gdp_decode.py
pytest -s tests/cli/test_cli_cmds.py
pytest -s tests/cli/test_cli_cmds_gpu.py
pytest -s tests/moe/test_bgmv_moe.py
pytest -s tests/moe/test_bgmv_moe_lora_delta.py
pytest -s tests/infra/test_artifacts.py
# Cover the API gate without enrolling experimental backend tests; the only
# exception is the CPU-only host planner of the Cake SM90 VSA backend below.
pytest -s tests/experimental/test_experimental_api.py
pytest -s tests/experimental/test_cake_vsa_sm90.py -k '(test_plan or test_small_route_rule or test_sliced_routes or test_cluster_one_wave or test_split_variants or test_stage_table) and not lifetime'
