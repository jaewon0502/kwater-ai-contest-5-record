#!/usr/bin/env bash
# autopilot 작업 session:n27_b → colab/session_next27.sh (설정 colab/v1/next27_b.json). tools/next27_configs.py 가 쓴 파일.
KW_N27=b exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/session_next27.sh" "$@"
