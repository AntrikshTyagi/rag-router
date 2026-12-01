#!/usr/bin/env bash
# v2: one gpu-submit job on ece-nebula21. Starts Qdrant and vLLM, runs run_pipeline.sh phases,
# and always stops both servers again. Submit as group16 from the repo folder:
#
#   sudo -u group16 -H bash
#   cd /home/group16/ece750-proj
#   gpu-submit bash scripts/nebula_job.sh check      # first job: GPU, servers, tests (~10 min)
#   gpu-submit bash scripts/nebula_job.sh vec10 graph10 index30 index40 index50
#                                                    # builds; each paused job queues the rest,
#                                                    # starting from the phase that paused
#   gpu-submit bash scripts/nebula_job.sh e3         # an experiment (prefix caching off)
#   gpu-submit bash scripts/nebula_job.sh judge      # E3's judge: serves judge.model, not the generator
#
# Rules from /opt/gpu-queue/tasks.py: each job runs at most 2 hours (stopped at 1:59, killed 5 s
# later), one job runs at a time on the server, and each user may have one job waiting.
# So this script:
#   - sets RAGROUTER_DEADLINE, and graph builds pause before a batch that would not finish
#     (exit 75, every finished batch saved);
#   - on a pause, queues the same job again (CHAIN=0 to stop that), at the back of the queue,
#     behind any other group already waiting;
#   - runs each server in its own process group and stops it on any exit, so nothing is left
#     holding the GPU after the job.
# Logs: gpu_job_<pid>.log in this folder (written by gpu-submit), plus ~/gpu_reports/job_<time>/.
set -uo pipefail
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"   # this branch's scripts (run_pipeline.sh, queue features)
# REPO: the checkout to run in (v1 on nebula21 is a second checkout of `staging`); default: this one.
cd "${REPO:-$SCRIPTS/..}" || { echo "job: no such checkout: ${REPO:-}"; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # import this checkout's ragrouter, not the installed one

# The queue can hand the same job out again: tasks.py uses task_acks_late with a Redis broker,
# whose default visibility timeout (1 h) is shorter than the 2-hour job limit, so a job still
# running after an hour is delivered a second time once the worker is free (seen 2026-11-29:
# the first build job ran 5 times). A repeat writes to the same log file as the original, which
# already ends with "job: finished". Exit at once in that case: the work continues through the
# part this job queued itself, which waits its turn behind other groups.
SELF_LOG="$(readlink -f "/proc/$$/fd/1" 2>/dev/null || true)"
if [[ -z "${NEBULA_QUEUE:-}" && -f "$SELF_LOG" ]] && grep -q "^job: finished with code\|^job: stop signal received" "$SELF_LOG"; then
  echo "job: repeat delivery of a job that already ran ($(date -u '+%H:%M UTC')); exiting without the GPU"
  exit 0
fi

START=$(date +%s)
LIMIT_S="${JOB_LIMIT_S:-7140}"                 # tasks.py soft_time_limit
export RAGROUTER_DEADLINE=$((START + LIMIT_S - 480))   # 8 min kept for shutdown
VLLM_ENV="${VLLM_ENV:-$HOME/vllm-env}"
export PROJ_ENV="${PROJ_ENV:-$HOME/proj-env}"
export HF_HOME="${HF_HOME:-$HOME/hf-cache}"
export HF_HUB_OFFLINE=1                        # weights were downloaded by nebula_setup.sh
export QDRANT_STORAGE="${QDRANT_STORAGE:-$HOME/qdrant_storage}"   # = vector.storage_root
LOG="$HOME/gpu_reports/job_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG"
PHASES=("$@")
[[ ${#PHASES[@]} -eq 0 ]] && { echo "usage: nebula_job.sh check | <run_pipeline.sh phases>"; exit 2; }

# Prefix caching speeds up graph builds without changing the graph. Never for measured
# experiments (E2-E4): repeated questions would get faster on each repeat.
PREFIX=1
for p in "${PHASES[@]}"; do
  case "$p" in graph10|resume10|index30|index40|index50|index100|vec10|vec30|vec50|verify|swap30|check) ;; *) PREFIX=0 ;; esac
done

# A job of only judge phases serves the judge model (gpt-oss-20b) in place of the generator.
JUDGE=1
for p in "${PHASES[@]}"; do
  case "$p" in judge|judgecheck) ;; *) JUDGE=0 ;; esac
done
export JUDGE

PIDS=()
stop_servers() {
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null; done
  sleep 3
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null; done
  PIDS=()
}
trap stop_servers EXIT
CHILD=""
# Bash runs traps only between commands, so long steps run in the background and the script
# waits on them; a stop signal then shuts everything down at once, inside tasks.py's 5 seconds.
# Stop the whole tree under the running step (run_pipeline.sh, tee, the Python process), not just
# its top shell: on 2026-11-29 a stopped job's build kept running after the job ended.
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill -TERM "$1" 2>/dev/null; }
on_stop() {
  echo "job: stop signal received, shutting down"
  [[ -n "$CHILD" ]] && kill_tree "$CHILD"
  # A job stopped by the time limit still queues its next part (every finished batch is saved).
  if [[ "${CHAIN:-1}" == "1" && "${PHASES[0]}" != "check" && ! -f "$HOME/gpu_queue.txt" ]]; then
    NEXT=("${PHASES[@]}")
    [[ -s "${RESUME_FILE:-}" ]] && mapfile -t NEXT < "$RESUME_FILE"
    echo "job: queueing the next part: ${NEXT[*]}"
    gpu-submit bash scripts/nebula_job.sh "${NEXT[@]}" > /dev/null 2>&1 &
  fi
  exit 143
}
trap on_stop TERM INT

echo "job: $(hostname) as $(whoami), $(basename "$PWD") at $(git log --oneline -1), phases: ${PHASES[*]}"
echo "job: deadline for new batches $(date -d "@$RAGROUTER_DEADLINE" '+%H:%M'), prefix caching $PREFIX, judge model $JUDGE"
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader

setsid bash scripts/start_qdrant.sh > "$LOG/qdrant.log" 2>&1 &
PIDS+=($!)
# The judge server comes from this branch's script, so v1 and v2 are judged by the same settings.
VLLM_SCRIPT=ragrouter/serving/start_vllm.sh
[[ "$JUDGE" == "1" ]] && VLLM_SCRIPT="$SCRIPTS/../ragrouter/serving/start_vllm.sh"
PATH="$VLLM_ENV/bin:$PATH" VLLM_PREFIX_CACHING=$PREFIX setsid bash "$VLLM_SCRIPT" > "$LOG/vllm.log" 2>&1 &
VLLM_PID=$!
PIDS+=($VLLM_PID)

echo -n "job: waiting for vLLM "
for _ in $(seq 900); do   # up to 30 min: first start compiles CUDA graphs
  curl -sf localhost:8000/v1/models > /dev/null && break
  kill -0 "$VLLM_PID" 2>/dev/null || { echo; echo "job: vLLM exited during startup:"; tail -n 40 "$LOG/vllm.log"; exit 1; }
  sleep 2; echo -n .
done
echo
curl -sf localhost:8000/v1/models > /dev/null || { echo "job: vLLM not up after 30 min"; tail -n 40 "$LOG/vllm.log"; exit 1; }
grep -m1 "GPU KV cache size" "$LOG/vllm.log" || true
echo "job: vLLM up after $(( $(date +%s) - START ))s"
curl -sf localhost:6333/readyz > /dev/null || { sleep 10; curl -sf localhost:6333/readyz > /dev/null; } \
  || { echo "job: Qdrant not up"; tail -n 20 "$LOG/qdrant.log"; exit 1; }

if [[ "${PHASES[0]}" == "check" ]]; then
  bash scripts/gpu_session.sh env services preflight extraction skeleton &
else
  export RESUME_FILE="${RESUME_FILE:-$LOG/resume_phases}"
  bash "$SCRIPTS/run_pipeline.sh" "${PHASES[@]}" &
fi
CHILD=$!
wait "$CHILD"
RC=$?
CHILD=""

stop_servers
if [[ $RC -eq 75 && "${CHAIN:-1}" == "1" && ! -f "$HOME/gpu_queue.txt" ]]; then
  NEXT=("${PHASES[@]}")
  [[ -s "$RESUME_FILE" ]] && mapfile -t NEXT < "$RESUME_FILE"   # skip phases that finished
  echo "job: paused for time; queueing the next part: ${NEXT[*]}"
  gpu-submit bash scripts/nebula_job.sh "${NEXT[@]}"
fi
echo "job: finished with code $RC after $(( ($(date +%s) - START) / 60 )) min"
exit $([[ $RC -eq 75 ]] && echo 0 || echo $RC)
