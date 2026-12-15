#!/usr/bin/env bash
# autopilot 작업 session:n27_p → colab/session_next27.sh (설정 colab/v1/next27_p.json). tools/next27_configs.py 가 쓴 파일.
KW_N27=p exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/session_next27.sh" "$@"
