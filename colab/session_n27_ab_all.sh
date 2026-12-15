#!/usr/bin/env bash
# autopilot 작업 session:n27_ab_all → colab/session_next27.sh (설정 colab/v1/next27_ab_all.json). tools/next27_configs.py 가 쓴 파일.
KW_N27=ab_all exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/session_next27.sh" "$@"
