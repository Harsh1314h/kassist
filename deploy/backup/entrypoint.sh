#!/bin/sh
# Runs backup.sh every day at BACKUP_TIME (UTC, HH:MM; default 02:30). A plain sleep loop
# instead of cron: no root daemon, and the schedule shows up in `docker compose logs`.
set -eu
BACKUP_TIME="${BACKUP_TIME:-02:30}"
echo "backup: daily at ${BACKUP_TIME} UTC; keeping ${BACKUP_KEEP_DAYS:-14} days"
while true; do
  now=$(date -u +%s)
  next=$(date -u -d "$(date -u +%Y-%m-%d) ${BACKUP_TIME}" +%s 2>/dev/null \
         || date -u -D '%Y-%m-%d %H:%M' -d "$(date -u +%Y-%m-%d) ${BACKUP_TIME}" +%s)
  [ "$next" -le "$now" ] && next=$((next + 86400))
  echo "backup: next run in $(( (next - now) / 60 )) minutes"
  sleep $((next - now))
  /usr/local/bin/backup.sh || echo "backup: FAILED (will retry tomorrow)" >&2
done
