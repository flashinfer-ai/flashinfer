# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

# Experimental SM107 backend of the QSA stage-1 prefill top-k block indexer
# over flat BF16 keys. Reached only through
# flashinfer.qsa.qsa_prefill_topk_indexer; nothing is imported here so that
# importing flashinfer never builds or loads this package.
