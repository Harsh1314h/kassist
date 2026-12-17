#!/usr/bin/env bash
# Deploy or update kassist on the server:  ./deploy/deploy.sh [git-ref]
# Pulls the code, builds images, applies database migrations, restarts, and checks that
# the site answers. Rolling back = ./deploy/deploy.sh <previous tag>.
set -euo pipefail
cd "$(dirname "$0")/.."
REF="${1:-main}"
COMPOSE=(docker compose -f deploy/docker-compose.prod.yml)

git fetch --tags --quiet origin
git checkout --quiet "$REF"
[ "$REF" = "main" ] && git pull --quiet --ff-only origin main
export KASSIST_VERSION
KASSIST_VERSION="$(git describe --tags --always)"
echo "deploying ${KASSIST_VERSION}"

"${COMPOSE[@]}" build --pull
"${COMPOSE[@]}" up -d postgres qdrant ollama
"${COMPOSE[@]}" run --rm --no-deps api kassist db upgrade
"${COMPOSE[@]}" up -d --remove-orphans
"${COMPOSE[@]}" up -d ollama-pull

DOMAIN=$(grep -E '^KASSIST_DOMAIN=' deploy/.env | cut -d= -f2 | cut -d' ' -f1)
URL="https://${DOMAIN}"
case "$DOMAIN" in :*) URL="http://localhost${DOMAIN}" ;; esac   # behind Tailscale Funnel
for _ in $(seq 1 30); do
  if curl -fsS "${URL}/health/live" >/dev/null 2>&1; then
    echo "OK: ${URL} is up (${KASSIST_VERSION})"
    exit 0
  fi
  sleep 5
done
echo "The site did not answer within 150 s. Check: ${COMPOSE[*]} logs --tail 100" >&2
exit 1
