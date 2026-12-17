#!/bin/sh
# Restore a backup made by backup.sh:  restore.sh /backups/<timestamp>
# Stop the api and worker first (docker compose stop api worker), then start them again.
set -eu
DIR="${1:?usage: restore.sh /backups/<timestamp>}"
COLLECTION="${QDRANT_COLLECTION:-kassist_chunks}"
( cd "$DIR" && sha256sum -c SHA256SUMS )

echo "restore: postgres"
pg_restore --clean --if-exists --no-owner --dbname="${PGDATABASE}" "${DIR}/postgres.dump"

if [ -f "${DIR}/qdrant.snapshot" ]; then
  echo "restore: qdrant collection ${COLLECTION}"
  auth=""
  [ -n "${QDRANT_API_KEY:-}" ] && auth="api-key: ${QDRANT_API_KEY}"
  curl -fsS -X POST -H "$auth" \
       "${QDRANT_URL}/collections/${COLLECTION}/snapshots/upload?priority=snapshot&wait=true" \
       -F "snapshot=@${DIR}/qdrant.snapshot" >/dev/null
fi

echo "restore: uploaded originals"
tar -xzf "${DIR}/uploads.tar.gz" -C /var/lib/kassist
echo "restore: done"
