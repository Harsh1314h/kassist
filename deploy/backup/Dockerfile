# Backup runner: pg_dump (same major as the database), curl for Qdrant snapshots, rclone
# for an optional off-server copy (e.g. Oracle Object Storage, S3-compatible, free 20 GB).
FROM postgres:16-alpine
RUN apk upgrade --no-cache && apk add --no-cache curl rclone tar gzip tzdata
COPY backup.sh restore.sh entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/backup.sh /usr/local/bin/restore.sh /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
