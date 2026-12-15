#!/usr/bin/env bash
# autopilot 작업 session:q21c_bench: colab/session_q21c.sh 의 한 조각(Q21C_PART=bench). 기록은 $KW_PERSIST/sessions/q21c_bench/.
export Q21C_TAG=q21c_bench Q21C_PART=bench
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/session_q21c.sh" "$@"
