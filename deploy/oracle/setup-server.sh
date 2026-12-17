#!/usr/bin/env bash
# One-time preparation of a fresh Oracle Cloud "Always Free" Ubuntu server (ARM Ampere A1)
# for kassist. Run as the default `ubuntu` user:
#
#   curl -fsSLO https://raw.githubusercontent.com/<you>/<repo>/main/deploy/oracle/setup-server.sh
#   less setup-server.sh            # read it first
#   sudo bash setup-server.sh [duckdns-subdomain] [duckdns-token]
#
# What it does, and why:
#  * security updates now, and automatically from now on (unattended-upgrades)
#  * Docker Engine + Compose plugin from Docker's own apt repository
#  * opens ports 80/443 in the *server's* firewall — Oracle's Ubuntu images ship iptables
#    rules that reject everything except SSH, in addition to the VCN security list
#  * a 4 GB swap file, so a memory spike slows the box down instead of killing a container
#  * fail2ban for SSH; password logins stay disabled (Oracle images use keys only)
#  * optional: keeps a DuckDNS name pointed at this server's public IP
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo." >&2
  exit 1
fi
DUCK_DOMAIN="${1:-}"
DUCK_TOKEN="${2:-}"
TARGET_USER="${SUDO_USER:-ubuntu}"
export DEBIAN_FRONTEND=noninteractive

echo "== system updates"
apt-get update -q
apt-get upgrade -yq
apt-get install -yq ca-certificates curl git gnupg unattended-upgrades fail2ban \
  iptables-persistent netfilter-persistent
dpkg-reconfigure -f noninteractive unattended-upgrades

echo "== Docker"
if ! command -v docker >/dev/null; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  . /etc/os-release
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -q
  apt-get install -yq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
usermod -aG docker "$TARGET_USER"
systemctl enable --now docker

echo "== firewall: allow HTTP/HTTPS (SSH stays open)"
for port in 80 443; do
  iptables -C INPUT -p tcp --dport "$port" -m state --state NEW -j ACCEPT 2>/dev/null \
    || iptables -I INPUT 5 -p tcp --dport "$port" -m state --state NEW -j ACCEPT
done
iptables -C INPUT -p udp --dport 443 -j ACCEPT 2>/dev/null \
  || iptables -I INPUT 5 -p udp --dport 443 -j ACCEPT   # HTTP/3
netfilter-persistent save

echo "== swap"
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 4G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

echo "== fail2ban (SSH)"
cat > /etc/fail2ban/jail.d/sshd.local <<'JAIL'
[sshd]
enabled = true
maxretry = 5
bantime = 1h
JAIL
systemctl enable --now fail2ban
systemctl restart fail2ban

if [ -n "$DUCK_DOMAIN" ] && [ -n "$DUCK_TOKEN" ]; then
  echo "== DuckDNS: ${DUCK_DOMAIN}.duckdns.org -> this server"
  install -d -m 700 -o "$TARGET_USER" "/home/${TARGET_USER}/duckdns"
  cat > "/home/${TARGET_USER}/duckdns/update.sh" <<DUCK
#!/bin/sh
curl -fsS "https://www.duckdns.org/update?domains=${DUCK_DOMAIN}&token=${DUCK_TOKEN}&ip=" \
  -o /home/${TARGET_USER}/duckdns/last.log
DUCK
  chmod 700 "/home/${TARGET_USER}/duckdns/update.sh"
  chown "$TARGET_USER" "/home/${TARGET_USER}/duckdns/update.sh"
  (crontab -u "$TARGET_USER" -l 2>/dev/null | grep -v duckdns; \
   echo "*/10 * * * * /home/${TARGET_USER}/duckdns/update.sh") | crontab -u "$TARGET_USER" -
  sudo -u "$TARGET_USER" "/home/${TARGET_USER}/duckdns/update.sh"
  echo "DuckDNS says: $(cat "/home/${TARGET_USER}/duckdns/last.log")"
fi

echo
echo "Done. Log out and back in (so '${TARGET_USER}' can use docker), then follow"
echo "docs/DEPLOYMENT.md from 'Get the code onto the server'."
