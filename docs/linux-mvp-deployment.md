# Linux HTTPS deployment

Vultr runs the v0.2.0 application at **https://ict-bisang.kro.kr/** from commit
`07b7c74754bf078aca9e7fd85c3958b9dbaa2f65`. The immediate rollback release is
`f8dfa9cd73a37ab209b6da6c1bd1cf46a738af1a` and both expect schema
`0002_authentication`. Caddy handles TLS and proxies to one FastAPI worker
on `127.0.0.1:8000`. The application enforces sessions, role permissions and
the proxy and Origin contract. [Architecture](application-design.md)

## Runtime and layout

Use independent CPython 3.11.18, PyTorch 2.9.1+cu126 and TorchVision
0.24.1+cu126 with CPU FP32. The Portable P0 v1.0.0 manifest pins this exact
Linux profile. The `cu126` wheels include CUDA libraries while the service uses CPU.
Node 24.22.1 includes npm 11.19.1
and is used during the build.

| Path | Purpose |
| --- | --- |
| `/opt/ict/repository` | Git clone and source for deployment worktrees |
| `/opt/ict/releases/<commit>` | Release checkout, Vite build and venv or venv link |
| `/opt/ict/current` | Link to the active release |
| `/opt/ict/tools` | Independent CPython and Node toolchains |
| `/var/lib/ict/model-workspace` | P0 installation and the verified archive under `outputs/portable-bundles/.archives` |
| `/var/lib/ict/app` | SQLite database, WAL/SHM as applicable, images, staging and review history |
| `/var/lib/ict/cache` | Runtime cache |
| `/etc/ict` | Root-owned service environment and proxy token |

Run the provisioning commands as an administrator on an audited host.
Use the distro development headers for CPython (OpenSSL, zlib, bzip2,
readline, SQLite, libffi, lzma, gdbm, ncurses, expat and libuuid) and install
`libglib2.0-0t64` and `libgl1` for model libraries. Follow the official
Cloudsmith instructions for Caddy. Caddy 2.11.9 was used on the Vultr host.
[CPython release and SHA-256](https://www.python.org/downloads/release/python-31118/) ·
[Node 24.22.1](https://nodejs.org/dist/v24.22.1/) ·
[Caddy packages](https://caddyserver.com/docs/install)

Create the `ict` system user with home `/var/lib/ict`, a dedicated `ict`
group and `/usr/sbin/nologin`. Keep source and venv root-owned and readable
by the service. Grant ownership of app, model-workspace and cache to `ict`.

```bash
getent group ict >/dev/null || groupadd --system ict
getent passwd ict >/dev/null || useradd --system --gid ict --home-dir /var/lib/ict --shell /usr/sbin/nologin ict
install -d -m 0755 /opt/ict /opt/ict/releases /opt/ict/tools /var/cache/ict
install -d -m 0751 /var/lib/ict
install -d -m 0750 -o ict -g ict /var/lib/ict/app /var/lib/ict/model-workspace /var/lib/ict/cache
install -d -m 0750 -o root -g ict /etc/ict
git clone --branch main --single-branch https://github.com/Sipsam/2026_ICT_Model.git /opt/ict/repository
```

Build verified CPython source with `./configure --prefix=/opt/ict/tools/python-3.11.18`,
`make -j4` and `make altinstall`. Verify the Node x64 tarball against the
official release checksums and extract the toolchain into `/opt/ict/tools`.

## Prepare a release

Set `release` to the operator-reviewed full commit SHA and use the approved
remote branch. Stage the release while the current service runs. Use an
independent venv per code update so the previous release remains available.

```bash
set -euo pipefail
release='<full-commit-sha>'
branch='<approved-branch>'
dir="/opt/ict/releases/$release"
git -C /opt/ict/repository fetch origin "refs/heads/$branch"
git -C /opt/ict/repository merge-base --is-ancestor "$release" FETCH_HEAD
install -d -m 0755 "$dir"
git -C /opt/ict/repository worktree add --detach "$dir/repository" "$release"
cd "$dir/repository"
/opt/ict/tools/python-3.11.18/bin/python3.11 -m venv "$dir/venv"
python="$dir/venv/bin/python"
export PIP_CACHE_DIR=/var/cache/ict/pip
"$python" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
mapfile -t pins < <("$python" -c '
import json
from pathlib import Path
profiles = json.loads(Path("src/ict_pipeline/inspection/default-bundle.json").read_text())["runtime_profiles"]
profile = next(x for x in profiles if x["system"] == "Linux" and x["device"] == "cpu")
print("\n".join(f"{k}=={v}" for k, v in profile["libraries"].items()))
')
test "${#pins[@]}" -gt 0
"$python" -m pip install -c configs/training/v2-constraints.txt '.[app,train-rf-detr,train-classification,train-anomaly]' "${pins[@]}"
"$python" -m pip check
"$dir/venv/bin/ict" bundle runtime-profile --device cpu
export PATH="/opt/ict/tools/node-v24.22.1-linux-x64/bin:$PATH"
npm --prefix frontend ci
npm --prefix frontend run build
test -f frontend/dist/index.html
test -f frontend/dist/.vite/manifest.json
test -d frontend/dist/assets
printf '%s\n' "$release" > "$dir/frontend.commit"
```

Use the same venv's `ict` as the unprivileged user. On first install, run
`runuser -u ict -- "$dir/venv/bin/ict" --workspace /var/lib/ict/model-workspace bundle download --provider github`.
Use `--provider drive` if GitHub is unavailable. The CLI checks the size,
SHA-256, installation contents and distribution contract. On updates, use
`bundle resolve-default` with the same Workspace to verify and reuse the
installation. The manifest records bundle ID
`88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613`,
archive size `1883503273` and SHA-256
`7bd09665bafe0bf4b274f9c56f1b6ff6ceca25724516ae77b9a7e32b3cc1752d`.
The original bundle remains research-only with deployment eligibility and
redistribution verification both false.

## Configure and start

Render the templates under [deploy/linux](../deploy/linux) with the exact DNS
name replacing `inspection.example.com`. Replace `acme-contact@example.com`
with the approved ACME contact in the host's Caddyfile and keep the actual
address out of Git. Save `app.env.example` as
`/etc/ict/app.env` with mode `0600`. On first install generate the shared
proxy token as root with `umask 077; openssl rand -hex 32 | tr -d '\n' > /etc/ict/proxy-token`.
Set the proxy token owner to `root:ict` and its mode to `0640`. Caddy
gets a copy through its systemd credential directory. Retain the token across
ordinary updates. Follow the [account bootstrap guide](step17/installation.md#최초-설치와-로그인) to create the first administrator.

On a dedicated Caddy instance, save the existing Caddyfile as an administrator
backup. Install the rendered template as `/etc/caddy/Caddyfile` and
`caddy-ict.conf` under `/etc/systemd/system/caddy.service.d/ict.conf`.
Keep the packaged Caddy data directory for ACME renewal. Run
`runuser -u caddy -- caddy validate --config /etc/caddy/Caddyfile`,
then `systemctl daemon-reload` and `systemctl enable --now caddy`.
If the vendor service was already running, restart it once to apply the
admin socket and systemd credentials. Future Caddyfile-only changes can use
`systemctl reload caddy` after validation. Keep request URI and headers
out of the access log. Caddy's outer upload ceiling is 33 MiB, with
the application applying its existing lower endpoint limits.

The site's automatic TLS policy uses free ZeroSSL ACME first and Let's Encrypt
ACME as the fallback. Caddy 2.11.9 obtains ZeroSSL external account binding
credentials using the configured contact when creating the ACME account.
Keep Caddy's persistent state in `/var/lib/caddy/.local/share/caddy` so it can
reuse the certificate and account for renewal. Caddy schedules renewal and
handles ACME challenges through the public listener. Keep the site's DNS
records and TCP 80 and 443 reachable.
[Caddy 2.11.9 ACME issuer](https://github.com/caddyserver/caddy/blob/v2.11.9/modules/caddytls/acmeissuer.go) ·
[Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https) ·
[ZeroSSL ACME](https://zerossl.com/features/acme)

Install `ict.service` into `/etc/systemd/system/` and run
`systemctl daemon-reload`. With ICT stopped, migrate and switch the release.

```bash
runuser -u ict -- "$dir/venv/bin/ict" app db upgrade --app-root /var/lib/ict/app
runuser -u ict -- "$dir/venv/bin/ict" app auth bootstrap-admin --app-root /var/lib/ict/app --username ict-admin --display-name 'ICT Administrator'
ln -s "$dir" /opt/ict/current.next
mv -Tf /opt/ict/current.next /opt/ict/current
systemd-analyze verify /etc/systemd/system/ict.service
systemctl enable --now ict
systemctl status ict caddy --no-pager
journalctl -u ict -n 50 --no-pager
```

`/health` is liveness. Anonymous `/ready` provides the readiness status with
null `bundle_id` and `error` fields. Confirm the bundle ID from `GET /v1/models`
with an active [application session](application-design.md#authentication-and-rbac). The service startup
check waits for HTTP readiness before systemd reports it active. A persistent startup failure triggers the four-minute timeout and
bounded restart policy. Verify
public HTTPS without relaxing certificate checks. Supply credentials at the
prompt instead of embedding them in the command or URL.

```bash
domain=ict-bisang.kro.kr
curl -sSI "http://$domain/"
curl -sSI "https://$domain/"
curl -fsS "https://$domain/ready"
curl -sS -o /dev/null -w "%{http_code}\n" "https://$domain/api/v1/dashboard"
printf 'X-ICT-Proxy-Token: %s\n' "$(cat /etc/ict/proxy-token)" |
  curl -fsS -H "Host: $domain" -H @- http://127.0.0.1:8000/ready
```

## Update, backup and rollback

For the v0.2.0 update from the authenticated Step 22 deployment, the migration
head remains `0002_authentication`. Verify that the active and staged releases
both accept the restored AppRoot before switching. Retain the current proxy,
administrator accounts, checked model Workspace and runtime profile.

Stage a reviewed commit with the release commands above. Verify its pin and
build marker before switching. For a consistent pre-migration backup, stop the
service, capture the entire AppRoot (database, WAL if present, images and
staging), then migrate and switch releases. Protect the backup as inspection
data and retain the previous release until acceptance.

```bash
systemctl stop ict
install -d -m 0700 /var/backups/ict
umask 077
archive="/var/backups/ict/app-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
tar -C /var/lib/ict -czf "$archive" app
tar -tzf "$archive" >/dev/null
```

For a failed release with a compatible DB revision, stop ICT, use the
previous release as `dir` in the link-switch commands, and start ICT again.
For an incompatible migration, retain the current AppRoot for recovery,
restore the pre-migration archive to a separate staging directory, verify it,
and switch the AppRoot while the service is stopped. Restoring an earlier
backup can exclude inspections written after the backup. Store any separate
backup of the proxy configuration and Caddy's ACME state as private material.
