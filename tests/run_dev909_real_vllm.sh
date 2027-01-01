#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
# Run the real-dev909 CPU tests on a host that already has a vLLM environment.
# Set REMOTE to the target ssh host and, optionally, PYTHON (default: python3).
set -euo pipefail

: "${REMOTE:?set REMOTE to the target ssh host}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
ARCHIVE=$(mktemp /tmp/fitq-dev909-archive.XXXXXX)
trap 'rm -f "$ARCHIVE"' EXIT

git -C "$ROOT" archive --format=zip --output="$ARCHIVE" HEAD \
    vllm_fitq tests/test_dev909_integration.py tests/test_fitq1_dynamic.py tests/test_ds_kv.py
sha256sum "$ARCHIVE"
RUNNER=$(base64 < "$ROOT/tests/dev909_memory_runner.py" | tr -d '\n')
ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE" \
    "PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' $PYTHON -c 'import base64;exec(base64.b64decode(\"$RUNNER\"))'" \
    < "$ARCHIVE"
