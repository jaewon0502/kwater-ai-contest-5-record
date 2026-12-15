#!/usr/bin/env bash
# autopilot 작업 session:q21b_all: colab/session_q21b.sh 의 한 조각(Q21B_PART=none). 기록은 $KW_PERSIST/sessions/q21b_all/.
export Q21B_TAG=q21b_all Q21B_PART=none
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/session_q21b.sh" "$@"
