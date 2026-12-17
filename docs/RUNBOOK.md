# Runbook — operating kassist

Everything an administrator does after [DEPLOYMENT.md](DEPLOYMENT.md). All commands run on
the server in the `kassist` folder; `dc` below stands for
`docker compose -f deploy/docker-compose.prod.yml` (add `alias dc='docker compose -f deploy/docker-compose.prod.yml'` to `~/.bashrc`).

## Everyday

| Task | Command / place |
|---|---|
| Add or remove documents, choose who may read them | UI → **Documents** (admin) |
| See adoption and quality | UI → **Usage** (admin), **Quality** |
| Give a person access (company sign-in) | `dc exec api kassist users add asha@company.com --groups hr,all-staff` |
| Make someone an administrator | `dc exec api kassist users add asha@company.com --admin` |
| Remove a person's access (leaver) | `dc exec api kassist users disable asha@company.com` — effective within 30 s |
| List people | `dc exec api kassist users list` |
| API key for a script or integration | `dc exec api kassist keys create --name "HR bot" --groups hr --expires-days 90` |
| Replace a key (rotation, suspected leak) | `dc exec api kassist keys rotate <key-id>` (prints the new key; old one stops working) |
| Revoke a key | `dc exec api kassist keys revoke <key-id>` |
| Keys close to expiry / unused keys | `dc exec api kassist keys list` (expiry and last use per key) |

## Deploy, update, roll back

```bash
./deploy/deploy.sh            # latest main: pull, build, migrate, restart, smoke test
./deploy/deploy.sh v1.0.0     # a specific release; also how to roll back
```

The deploy runs database migrations (`kassist db upgrade`) before starting the new
version. Migrations only add to the schema, so rolling back the code to the previous
release keeps working against the upgraded database.

## Health and logs

```bash
dc ps                                   # every service should be "Up" / "healthy"
dc logs --tail 100 api                  # or worker, ui, caddy, backup, ollama
dc logs -f worker                       # follow document processing
curl -s https://<domain>/health/live    # from anywhere
dc exec api python -c "import urllib.request,json;print(json.load(urllib.request.urlopen('http://127.0.0.1:8000/health/ready')))"
```

Every log line is JSON with a `request_id`; every answer in the API response carries a
`trace_id` and `interaction_id`, so a user's report ("this answer was wrong") leads to the
log lines and the audit-log row.

## Backups and restore

Backups run nightly (02:30 UTC) into the `backups` volume; 14 days are kept.

```bash
dc exec backup backup.sh                       # take one now
dc exec backup ls -1 /backups                  # list them
```

**Restore** (after data loss, or onto a new server — copy `deploy/.env` there first):

```bash
dc stop api worker
dc exec backup restore.sh /backups/<timestamp>   # verifies checksums first
dc start api worker
```

Restore was tested end to end: a deleted document came back with its search index and
original file, and answered questions again.

**New server from scratch:** DEPLOYMENT.md steps 1–4 with the *same* `deploy/.env`, then
`./deploy/deploy.sh`, copy the backup folder into the `backups` volume (or fetch it with
rclone), and restore as above.

## Incidents

| Symptom | Likely cause | What to do |
|---|---|---|
| Answers take 20–60 s instead of 1–2 s | Free Groq quota used up for today; the local model is answering | Nothing — it recovers when the quota resets. `dc logs api \| grep quota_exhausted` confirms |
| "The language model is unavailable" | Groq down *and* Ollama not ready | `dc ps ollama`; `dc up -d ollama ollama-pull` |
| Document stuck in `queued` | Worker stopped | `dc ps worker`; `dc up -d worker`. Jobs resume where they were |
| Document `failed`: "Parsing took longer than 120 s" | Damaged or extremely complex file | Re-export the file (e.g. "Save as PDF") or split it, upload again |
| Document `failed`: "Internal error" | See the worker log for the stack trace | Fix the cause, then **Re-index** on the Documents page |
| Site unreachable, certificate errors | DNS not pointing at the server, or ports 80/443 closed | `cat ~/duckdns/last.log` should say `OK`; check the Oracle security list and `sudo iptables -L INPUT` |
| Disk filling up | Backups, logs or uploads | `df -h`; `docker system df`; lower `BACKUP_KEEP_DAYS` |
| Suspected leaked key or session secret | — | Rotate/revoke the key. For `AUTH_SESSION_SECRET` or `AUTH_UI_SERVICE_TOKEN`: put new random values in `deploy/.env` and deploy (everyone signs in again) |

## Routine maintenance

* **Weekly:** merge Dependabot pull requests once CI is green, then deploy.
* **Monthly:** `dc exec api kassist keys list` — revoke keys not used for a long time;
  `dc exec api kassist retention purge` runs on demand to trim the audit log to
  `OBS_INTERACTION_RETENTION_DAYS` (90).
* **Quarterly:** test a restore on a spare machine; review who is an administrator
  (`kassist users list`).
* **Server updates:** security updates install automatically; reboot occasionally
  (`sudo reboot` — every service restarts by itself).
