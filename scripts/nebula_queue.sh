#!/usr/bin/env bash
# Shared GPU job list for group16 on ece-nebula21 (2026-11-30): v1 and v2 take turns.
#
# The queue lets each user have only one waiting job, so v1 and v2 can't each chain their own.
# Instead, ~/gpu_queue.txt lists tasks, one per line:   <checkout folder> <phase> <phase> ...
#   /home/group16/ece750-proj-v1 e3 routers integration e4
#   /home/group16/ece750-proj index30
# Lines starting with # are skipped. Each gpu-submit job runs the first task with
# scripts/nebula_job.sh (in that checkout, with its own model and config), then:
#   - every phase that passed is removed from the task;
#   - all passed:                 the task is removed;
#   - paused or stopped for time: what's left moves to the END of the list (so tasks take turns);
#   - failed:                     the task is commented out as "# FAILED <date>: ..." and the
#                                 list carries on with the other tasks;
# and, while tasks remain, the job queues the next one. Edit the file at any time: the next job
# reads it fresh. Start it (as group16, from any folder; logs go to ~/queue_logs):
#   cd ~/queue_logs && gpu-submit bash /home/group16/ece750-proj/scripts/nebula_queue.sh
# Stop after the current job: add a line "STOP" at the top of the file.
set -uo pipefail
Q="${GPU_QUEUE:-$HOME/gpu_queue.txt}"
SELF="$(readlink -f "$0")"
LOGS="$HOME/queue_logs"
mkdir -p "$LOGS"

# A repeat delivery of a job that already ran (see nebula_job.sh) shares its log file: skip it.
SELF_LOG="$(readlink -f "/proc/$$/fd/1" 2>/dev/null || true)"
if [[ -f "$SELF_LOG" ]] && grep -q "^queue: done" "$SELF_LOG"; then
  echo "queue: repeat delivery of a job that already ran ($(date -u '+%H:%M UTC')); exiting"
  exit 0
fi

active() { grep -v '^[[:space:]]*#' "$Q" 2>/dev/null | grep -v '^[[:space:]]*$'; }
queue_next() {
  if active | head -1 | grep -qx "STOP"; then
    echo "queue: STOP at the top of $Q; not queueing more"
  elif [[ -n "$(active)" ]]; then
    echo "queue: next task: $(active | head -1)"
    (cd "$LOGS" && gpu-submit bash "$SELF")
  else
    echo "queue: list empty; nothing more to queue"
  fi
  echo "queue: done"
}

LINE="$(active | head -1)"
if [[ -z "$LINE" || "$LINE" == "STOP" ]]; then
  echo "queue: nothing to run (${LINE:-empty list})"; echo "queue: done"; exit 0
fi
read -r REPO_DIR PHASE_STR <<< "$LINE"
read -ra PHASES <<< "$PHASE_STR"
echo "queue: $(date -u '+%Y-%m-%d %H:%M UTC') task: $LINE"

DONE_FILE="$(mktemp)"
export REPO="$REPO_DIR" CHAIN=0 NEBULA_QUEUE=1 DONE_FILE RESUME_FILE="$(mktemp)"
bash "$(dirname "$SELF")/nebula_job.sh" "${PHASES[@]}" &
CHILD=$!
STOPPED=0
trap 'STOPPED=1; echo "queue: stop signal received"; kill -TERM "$CHILD" 2>/dev/null' TERM INT
wait "$CHILD"; RC=$?
[[ $STOPPED == 1 ]] && { wait "$CHILD" 2>/dev/null; RC=143; }
trap - TERM INT

# Phases still to do: the task's phases minus those that passed (order kept).
LEFT=()
for p in "${PHASES[@]}"; do grep -qx "$p" "$DONE_FILE" || LEFT+=("$p"); done
rm -f "$DONE_FILE" "$RESUME_FILE"

# Rewrite the list: drop the first active line, then add back what's left as the outcome says.
python3 - "$Q" "$LINE" "$REPO_DIR" "$RC" "${LEFT[@]}" <<'PY'
import sys, time
q, line, repo, rc, left = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
lines = open(q).read().splitlines()
for i, l in enumerate(lines):
    if l.strip() == line.strip():
        del lines[i]
        break
rest = " ".join([repo] + left)
if not left:
    print(f"queue: task finished: {line}")
elif rc in (0, 75, 143):   # paused or stopped for time: to the back of the list
    lines.append(rest)
    print(f"queue: paused; moved to the end: {rest}")
else:
    lines.insert(0, f"# FAILED {time.strftime('%m-%d %H:%M')} (code {rc}): {rest}")
    print(f"queue: FAILED (code {rc}); commented out: {rest}")
open(q, "w").write("\n".join(lines) + "\n")
PY
echo "queue: list now:"; sed 's/^/  /' "$Q"
queue_next
exit 0
