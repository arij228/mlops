#!/bin/bash
PROJECT_DIR="/home/arij/first-name-last-name-class-ml_project"
HASH_FILE="$PROJECT_DIR/.last_hash"

cd "$PROJECT_DIR" || exit 1

# Check for local file changes OR new commits on GitHub
git fetch origin main >/dev/null 2>&1
LOCAL_HASH=$(find "$PROJECT_DIR" -maxdepth 1 \( -name "*.py" -o -name "*.csv" \) -exec sha256sum {} + | sort | sha256sum | awk '{print $1}')
REMOTE_COMMIT=$(git rev-parse origin/main 2>/dev/null)
COMBINED_STATE="${LOCAL_HASH}_${REMOTE_COMMIT}"

if [ ! -f "$HASH_FILE" ] || [ "$(cat "$HASH_FILE")" != "$COMBINED_STATE" ]; then
    echo "$COMBINED_STATE" > "$HASH_FILE"
    echo "[$(date)] Change detected — running Prefect pipeline..." >> "$PROJECT_DIR/cron.log"
    "$PROJECT_DIR/venv/bin/python" "$PROJECT_DIR/pipeline_prefect.py" --flow all >> "$PROJECT_DIR/cron.log" 2>&1
fi
