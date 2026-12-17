#!/bin/sh
# One consistent backup of everything kassist needs to come back after losing the server:
#   postgres.dump  documents registry, users, API keys (hashes), audit log, feedback
#   qdrant.snapshot the vector index (also rebuildable from the originals, but slowly)
#   uploads.tar.gz  the original uploaded files
# Written to /backups/<timestamp>/, older than BACKUP_KEEP_DAYS removed, and copied off
# the server when BACKUP_RCLONE_REMOTE is set (e.g. "oci:kassist-backups").
set -eu
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DIR="/backups/${STAMP}"
COLLECTION="${QDRANT_COLLECTION:-kassist_chunks}"
mkdir -p "$DIR"
echo "backup: ${DIR}"

pg_dump --format=custom --no-owner --file="${DIR}/postgres.dump"

auth=""
[ -n "${QDRANT_API_KEY:-}" ] && auth="api-key: ${QDRANT_API_KEY}"
if curl -fsS -H "$auth" "${QDRANT_URL}/collections/${COLLECTION}" >/dev/null 2>&1; then
  name=$(curl -fsS -X POST -H "$auth" "${QDRANT_URL}/collections/${COLLECTION}/snapshots?wait=true" \
         | sed -n 's/.*"name":"\([^"]*\)".*/\1/p')
  curl -fsS -H "$auth" -o "${DIR}/qdrant.snapshot" \
       "${QDRANT_URL}/collections/${COLLECTION}/snapshots/${name}"
  curl -fsS -X DELETE -H "$auth" "${QDRANT_URL}/collections/${COLLECTION}/snapshots/${name}" >/dev/null
else
  echo "backup: no Qdrant collection yet, skipping the index"
fi

tar -czf "${DIR}/uploads.tar.gz" -C /var/lib/kassist uploads
( cd "$DIR" && sha256sum * > SHA256SUMS )
du -sh "$DIR"

find /backups -mindepth 1 -maxdepth 1 -type d -mtime "+${BACKUP_KEEP_DAYS:-14}" -exec rm -rf {} +

if [ -n "${BACKUP_RCLONE_REMOTE:-}" ]; then
  rclone copy "$DIR" "${BACKUP_RCLONE_REMOTE}/${STAMP}" --config "${RCLONE_CONFIG:-/backups/rclone.conf}"
  echo "backup: copied to ${BACKUP_RCLONE_REMOTE}/${STAMP}"
fi
echo "backup: done"
