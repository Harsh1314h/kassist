#!/usr/bin/env bash
# Fill every empty secret in deploy/.env with a strong random value. Safe to re-run:
# existing values are kept (changing POSTGRES_PASSWORD later needs a database reset).
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || cp .env.prod.example .env
gen() { python3 -c "import secrets; print(secrets.token_urlsafe($1))" 2>/dev/null \
        || openssl rand -base64 "$1" | tr -d '/+=\n' ; }
for name in POSTGRES_PASSWORD QDRANT_API_KEY GRAFANA_ADMIN_PASSWORD AUTH_UI_SERVICE_TOKEN AUTH_SESSION_SECRET; do
  if grep -qE "^${name}=.+" .env; then
    echo "keep     ${name}"
  else
    # letters and digits only: POSTGRES_PASSWORD is embedded in a connection URL
    value=$(gen 48 | tr -dc 'A-Za-z0-9' | head -c 48)
    if grep -qE "^${name}=" .env; then
      sed -i "s|^${name}=.*|${name}=${value}|" .env
    else
      echo "${name}=${value}" >> .env
    fi
    echo "generated ${name}"
  fi
done
chmod 600 .env
echo "Secrets are in deploy/.env (readable only by you). Back this file up somewhere safe."
