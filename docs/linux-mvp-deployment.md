# Linux MVP on Vultr

The Caddy listener serves the integrated FastAPI application and its Vite
production build. FastAPI listens at `127.0.0.1:8000`. One Uvicorn worker
owns the model predictors and shares inference admission between both APIs.
Caddy authenticates the SPA, assets and APIs before proxying. The application
checks the actual peer, public Host, HTTPS Origin and a private proxy token.
Caddy preserves Origin and sets its own token. Uvicorn has forwarded header
processing disabled. Requests that mutate state or trigger inference require
the exact public Origin. The shared MVP login grants access to the same
inspection records and images for every operator.

## Host and network

The target is Ubuntu 24.04 x86_64 on Vultr, with four vCPUs, 8 GB RAM and
180 GB nominal storage. Audit listening ports, users, storage, swap and existing
services before provisioning. Verify the ED25519 host key against the Vultr
instance console before supplying credentials.

| Record | Name | Value |
| --- | --- | --- |
| A | `ict-bisang.kro.kr` | `64.176.224.70` |
| AAAA | `ict-bisang.kro.kr` | `2401:c080:1c02:0d52:5400:7ff:fe1e:bc51` |

Allow TCP 22, 80 and 443 in the host firewall and any attached Vultr Firewall
policy for both address families. Keep the current SSH session and verify a
second connection after firewall changes. For an already active UFW with
SSH allowed, use `ufw allow 80/tcp` and `ufw allow 443/tcp` and verify with
`ufw status verbose`. The Caddy template uses HTTP/1.1 and HTTP/2.
Check both A and AAAA from external and server resolvers, and diagnose ACME
with `journalctl -u caddy`. The shared `kro.kr` registrable domain may hit a
CA's issuance limit even with correct records. Follow the logged retry time
and verify a production certificate through a normal TLS client.
[Let's Encrypt rate limits](https://letsencrypt.org/docs/rate-limits/)

## Runtime and layout

Use independent CPython 3.11.18, PyTorch 2.9.1+cu126 and TorchVision
0.24.1+cu126 with CPU FP32. The Portable P0 v1.0.0 manifest pins this exact
Linux profile. The `cu126` wheels add CUDA libraries to disk even though the
process runs on CPU. Linux `+cpu` wheels need separately verified compatibility
evidence before use with this bundle. Node 24.22.1 includes npm 11.19.1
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
| `/etc/caddy/ict-auth.caddy` | Caddy-readable Basic Auth password hash |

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
branch='deploy/vultr-linux-mvp'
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
name replacing `inspection.example.com`. Save `app.env.example` as
`/etc/ict/app.env` with mode `0600`. On first install generate the shared
proxy token as root with `umask 077; openssl rand -hex 32 | tr -d '\n' > /etc/ict/proxy-token`.
Retain it across ordinary updates. Generate a strong, unique application
password in a password manager. Feed it to `caddy hash-password` through
stdin or its interactive prompt. Store one `username hash` line in
`/etc/caddy/ict-auth.caddy` with owner `root:caddy` and mode `0640`.
Keep the password local and separate from SSH credentials.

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

Install `ict.service` into `/etc/systemd/system/` and run
`systemctl daemon-reload`. With ICT stopped, migrate and switch the release.

```bash
runuser -u ict -- "$dir/venv/bin/ict" app db upgrade --app-root /var/lib/ict/app
ln -s "$dir" /opt/ict/current.next
mv -Tf /opt/ict/current.next /opt/ict/current
systemd-analyze verify /etc/systemd/system/ict.service
systemctl enable --now ict
systemctl status ict caddy --no-pager
journalctl -u ict -n 50 --no-pager
```

`/health` is liveness. `/ready` must return `ready` and the expected
bundle ID. A running process can return `503` if the bundle fails. Verify
public HTTPS without relaxing certificate checks. Supply credentials at the
prompt instead of embedding them in the command or URL.

```bash
domain=ict-bisang.kro.kr
curl -sSI "http://$domain/"
curl -sSI "https://$domain/"
curl -fsS --user ict-mvp "https://$domain/ready"
printf 'X-ICT-Proxy-Token: %s\n' "$(cat /etc/ict/proxy-token)" |
  curl -fsS -H "Host: $domain" -H @- http://127.0.0.1:8000/ready
```

## Update, backup and rollback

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

## Verification scope

Use a separate AppRoot for acceptance. Measure startup and request wall time,
process high-water RSS, available memory, swap and API reads while inference
runs. Compare thread counts on the same sample. End-to-end inference timing
depends on ROI count and host contention. Benchmark results represent an MVP
operating check. Final Test, cross-product generalization and multi-user
isolation require separate evidence.
