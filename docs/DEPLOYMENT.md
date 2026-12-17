# Deploying kassist (free, on Oracle Cloud)

This guide takes you from nothing to `https://<your-name>.duckdns.org` with company
sign-in, nightly backups and monitoring — at no cost. Allow about an hour the first time.
Design and trade-offs: [ADR-0015](adr/0015-free-production-deployment.md).

**What you need**

| | Where | Cost |
|---|---|---|
| An Oracle Cloud account | <https://www.oracle.com/cloud/free/> | Free ("Always Free"). A card is asked for to verify identity; Always Free resources are not charged |
| A Groq API key | <https://console.groq.com/keys> | Free tier |
| A web address | <https://www.duckdns.org> (sign in, create a subdomain) — or ask IT for `kassist.<company>.com` | Free |
| The code on GitHub | your private repository | Free |
| *Optional:* company sign-in | Microsoft Entra ID or Google Cloud console (app registration) | Free; IT may need to approve |

> **Before uploading real company documents:** agree with your IT/security team (1) that
> the documents may be stored on an Oracle Cloud server and (2) whether questions and
> document excerpts may be sent to Groq. If not, turn on private mode (step 6) — then
> nothing about a question leaves the server.

---

## 1. Create the server (Oracle Cloud console)

1. Sign in → **Compute → Instances → Create instance**.
2. **Name:** `kassist`. **Image:** *Canonical Ubuntu 24.04* (Change image).
3. **Shape:** *Change shape → Ampere → VM.Standard.A1.Flex*. Choose the most your free
   allowance allows (for example **2 OCPU / 12 GB** — the console shows "Always Free
   eligible"). kassist is sized to fit 12 GB.
4. **Networking:** keep the defaults (a new VCN with a public subnet), **Assign a public
   IPv4 address: yes**.
5. **SSH keys:** *Generate a key pair for me* → **download the private key** (keep it safe;
   you cannot download it again).
6. **Boot volume:** 100 GB is plenty (200 GB total is free).
7. **Create.** If you see *"Out of capacity for shape VM.Standard.A1.Flex"*, pick another
   *availability domain* in the Placement section, or try again later — free ARM capacity
   comes and goes.

**Open the web ports in Oracle's firewall:** instance page → the **subnet** link →
**Security Lists → Default Security List → Add Ingress Rules**:

| Source CIDR | IP protocol | Destination port |
|---|---|---|
| `0.0.0.0/0` | TCP | `80` |
| `0.0.0.0/0` | TCP | `443` |
| `0.0.0.0/0` | UDP | `443` |

(SSH port 22 is already open. Port 80 is needed for the HTTPS certificate and redirects.)

**Keep the free server from being reclaimed.** Oracle may reclaim Always Free instances it
considers idle for 7 days (per Oracle's documentation: CPU, network and — on A1 — memory
utilisation all below 20 %). kassist keeps the local AI model loaded in memory, which keeps
memory use above that line. To remove the risk completely, upgrade the account to
**Pay As You Go** (*Billing → Upgrade*): Always Free resources stay free, and Oracle does
not reclaim idle instances on paid accounts. If you do, also create a **budget alert**
(*Billing → Budgets*, amount $1) so you would hear about any charge immediately. Check
Oracle's current free-tier page — these rules have changed before.

## 2. Point a name at the server

On duckdns.org, create a subdomain (for example `acme-kassist`) and note your **token**.
The setup script in the next step keeps the name pointed at the server.

## 3. Prepare the server

From your computer (PowerShell or a terminal), connect with the key you downloaded:

```
ssh -i path\to\ssh-key.key ubuntu@<public-ip-of-the-instance>
```

On the server:

```bash
git clone https://github.com/<you>/<repo>.git kassist     # private repo: see note below
cd kassist
less deploy/oracle/setup-server.sh                        # read what it does
sudo bash deploy/oracle/setup-server.sh acme-kassist <duckdns-token>
exit                                                      # log out and back in once
```

The script installs security updates (and keeps installing them), Docker, opens ports
80/443 in Ubuntu's own firewall (Oracle images block them by default), adds swap and
fail2ban, and sets up the DuckDNS updater.

*Private repository:* create a **fine-grained personal access token** on GitHub with
read-only *Contents* access to this one repository, and use it as the password when
`git clone` asks — or add the server's SSH public key as a read-only **deploy key**.

## 4. Configure

```bash
cd kassist
cp deploy/.env.prod.example deploy/.env
./deploy/generate-secrets.sh          # fills every password and secret with random values
nano deploy/.env
```

Set at least:

```ini
KASSIST_DOMAIN=acme-kassist.duckdns.org
ACME_EMAIL=you@yourcompany.com
GROQ_API_KEY=gsk_...
```

`deploy/.env` holds every secret of the installation and is readable only by you. Keep a
copy in your password manager: without it, backups cannot be restored.

## 5. Start

```bash
./deploy/deploy.sh
```

The first run builds the images and downloads the AI models (about 10–20 minutes on the
ARM server). It ends with `OK: https://acme-kassist.duckdns.org is up`.

Create the first administrator key and load documents:

```bash
docker compose -f deploy/docker-compose.prod.yml exec api kassist keys create --name "Your Name" --admin
```

Open the site, sign in with that key, and upload documents on the **Documents** page —
choose which groups may read each one. To try it first with the fictional demo company's
documents (the ones [TESTING.md](TESTING.md) asks about):

```bash
docker compose -f deploy/docker-compose.prod.yml run --rm -v "$PWD/data:/app/data:ro" api kassist ingest /app/data/samples
docker compose -f deploy/docker-compose.prod.yml run --rm -v "$PWD/data:/app/data:ro" api kassist ingest /app/data/acl-demo --acl hr
```

Remove them later on the Documents page before loading real documents.

Then walk through [TESTING.md](TESTING.md) against the live address.

## 6. Private mode (optional)

For documents that must not leave the server, set in `deploy/.env`:

```ini
LLM_PRIVATE_MODE=true
```

and run `./deploy/deploy.sh`. Answers then come only from the local model (slower: around
20–60 seconds each on the free ARM server).

## 7. Company sign-in (optional, recommended)

**Microsoft Entra ID** (Azure portal → *Microsoft Entra ID → App registrations → New
registration*):

* Name `kassist`; *Accounts in this organizational directory only*.
* Redirect URI: platform **Web**, `https://acme-kassist.duckdns.org/oauth2callback`.
* *Certificates & secrets → New client secret* → copy the **value**.
* Note the **Application (client) ID** and **Directory (tenant) ID**.

**Google Workspace** (Google Cloud console → *APIs & Services → OAuth consent screen*:
user type **Internal**; then *Credentials → Create credentials → OAuth client ID*):

* Application type **Web application**; authorised redirect URI
  `https://acme-kassist.duckdns.org/oauth2callback`.
* Note the client ID and secret.

Then on the server:

```bash
cp ui/.streamlit/secrets.toml.example deploy/ui-secrets/secrets.toml
nano deploy/ui-secrets/secrets.toml     # redirect_uri, cookie_secret, client_id, client_secret, server_metadata_url
chmod 600 deploy/ui-secrets/secrets.toml
```

and in `deploy/.env`:

```ini
AUTH_SSO_ENABLED=true
AUTH_SSO_ALLOWED_DOMAINS=yourcompany.com
AUTH_SSO_DEFAULT_GROUPS=all-staff
```

`./deploy/deploy.sh` again. The sign-in page now offers **Sign in with your company
account**. Anyone with an `@yourcompany.com` account gets the `all-staff` groups on first
sign-in; give people more access with
`docker compose -f deploy/docker-compose.prod.yml exec api kassist users add asha@yourcompany.com --groups hr,all-staff`
(add `--admin` for administrators).

## 8. Backups off the server (recommended)

Backups run every night at 02:30 UTC into the `backups` volume on the server. To also copy
them off the server, create a bucket in **Oracle Object Storage** (free: 20 GB), create a
*Customer Secret Key* (Profile → *Customer secret keys*), and write an rclone config inside
the backups volume:

```bash
docker compose -f deploy/docker-compose.prod.yml exec backup sh -c 'cat > /backups/rclone.conf' <<'EOF'
[oci]
type = s3
provider = Other
access_key_id = <customer secret key: access key>
secret_access_key = <customer secret key: secret>
endpoint = https://<namespace>.compat.objectstorage.<region>.oraclecloud.com
region = <region>
EOF
```

then set `BACKUP_RCLONE_REMOTE=oci:<bucket-name>` in `deploy/.env` and deploy again. Run a
backup on demand with
`docker compose -f deploy/docker-compose.prod.yml exec backup backup.sh`.

## 9. Monitoring (optional)

```bash
docker compose -f deploy/docker-compose.prod.yml --profile monitoring up -d
```

Grafana listens only on the server itself; reach it through an SSH tunnel:

```
ssh -i path\to\ssh-key.key -L 3000:localhost:3000 ubuntu@<public-ip>
```

then open <http://localhost:3000> (user `admin`, password `GRAFANA_ADMIN_PASSWORD` from
`deploy/.env`). For "is the site up" alerts, add `https://<domain>/health/live` to a free
uptime monitor such as UptimeRobot.

---

## No Oracle account? Run it on an always-on PC instead

The same stack runs on any machine with Docker that stays on (a spare office PC, a home
server). Instead of a public IP and DuckDNS, use **Tailscale Funnel** (free) for a
permanent `https://<machine>.<tailnet>.ts.net` address without opening your network:

1. Install Docker and Tailscale; `tailscale up`; enable Funnel for the machine in the
   Tailscale admin console.
2. In `deploy/.env`, set `KASSIST_DOMAIN=:80` (Caddy serves plain HTTP locally; Tailscale
   provides HTTPS) and leave `ACME_EMAIL` as any address.
3. `./deploy/deploy.sh`, then `tailscale funnel 80`.

Everything else in this guide applies unchanged.
