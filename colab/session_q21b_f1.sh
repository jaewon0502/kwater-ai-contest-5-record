#!/usr/bin/env bash
# autopilot 작업 session:q21b_f1: colab/session_q21b.sh 의 한 조각(Q21B_PART=f1). 기록은 $KW_PERSIST/sessions/q21b_f1/.
export Q21B_TAG=q21b_f1 Q21B_PART=f1
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/session_q21b.sh" "$@"
