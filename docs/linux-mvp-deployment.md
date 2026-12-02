# Linux MVP on Vultr

Application v0.2.0 serves the React login and inspection application over
HTTPS through Caddy. FastAPI listens at `127.0.0.1:8000`. One Uvicorn worker
owns the predictors and shares inference admission between both APIs. Caddy
preserves Origin and sets a private proxy token. Uvicorn disables forwarded
header processing. FastAPI checks the peer, public Host and proxy token,
requires the exact Origin for mutations or inference, and enforces application
sessions, CSRF and role permissions. Approved users share the organization’s
inspection records and images under the single-tenant contract.
[Authentication and permissions](authentication.md)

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
process runs on CPU. Linux `+cpu` used 3.3 GiB for the equivalent runtime and
passed standalone NMS and ROI Align on this host. The original Portable runtime
contract rejected that wheel pair. The Portable engine fingerprints cover the
profile validator and loader, so extending support requires separately verified
engine and bundle compatibility. The deployed runtime retains the bundled Linux
profile. Node 24.22.1 includes npm 11.19.1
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
| `/etc/caddy/ict-auth.caddy` | Historical Basic Auth material for pre-Step-22 rollback, where retained |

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
name replacing `inspection.example.com`. Replace `acme-contact@example.com`
with the approved ACME contact in the host's Caddyfile and keep the actual
address out of Git. Save `app.env.example` as
`/etc/ict/app.env` with mode `0600`. On first install generate the shared
proxy token as root with `umask 077; openssl rand -hex 32 | tr -d '\n' > /etc/ict/proxy-token`.
Set the proxy token owner to `root:ict` and its mode to `0640`. Caddy
gets a copy through its systemd credential directory. Retain the token across
ordinary updates. Follow the [account bootstrap guide](authentication.md#first-launch-and-account-administration) to create the first administrator. For a Step 22 migration, retain the existing Basic Auth configuration and its private hash file through HTTPS acceptance.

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

For an existing installation, check the certificate from an external client
with normal trust verification and review the Caddy journal before changing
issuers. Keep a working public certificate in place. If Let's Encrypt is
rate-limited and the host needs a certificate, back up the Caddyfile in a
root-only directory and validate a candidate containing only the ZeroSSL
issuer. Apply the site-local TLS change with a Caddy reload. After ZeroSSL
serves a publicly trusted certificate, back up and validate again before
adding the Let's Encrypt fallback. This sequence avoids sending a new Let's
Encrypt order during the logged retry window and keeps the working ZeroSSL
configuration available for rollback.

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
with an active [application session](authentication.md). The service startup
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

### Step 22 Caddy transition

Preserve the current Caddyfile, authentication include, service
configuration and previous release under a root-only backup. Keep Basic
Auth in place while deploying the application revision and verifying
HTTPS. Add `header_up X-ICT-Client-IP {http.request.remote.host}` to the
trusted reverse proxy, replacing incoming values. Verify TLS normally and
confirm that a request admitted by Basic Auth without an application
session receives the application's JSON 401 on business and model routes.
A Caddy 401 includes the Basic challenge and does not establish that test.

Validate the candidate with `runuser -u caddy -- caddy validate --config
/etc/caddy/Caddyfile` and reload with `systemctl reload caddy` when the
application checks pass. Remove only the Basic Auth block during this
switch. Preserve the issuer list, HSTS, proxy token, upload limits and
redirect policy. Verify the login and signup SPA routes, public assets,
anonymous API rejection and sign-in over HTTPS. Retain the former Caddyfile
for rapid restoration of the outer access boundary.

For the auth schema upgrade, verify a consistent stopped-service backup
and compare the old columns of inspection, evidence, reviews and audit
records before and after upgrade. Restore Basic Auth first if an incident
requires restricting public access. If the prior release requires an old
database, use the pre-migration snapshot only after verifying it would
preserve operator work. Keep the current AppRoot intact and use a forward
fix when post-migration data must remain available.

## Verification scope

Use a separate AppRoot for acceptance that writes business records. Use the
stateless `POST /v1/predictions` endpoint for a live inference check that
leaves production inspection records untouched. Measure startup and request
wall time, process high-water RSS, available memory, swap and API reads while
inference runs. Compare thread counts on the same sample. End-to-end inference timing
depends on ROI count and host contention. Benchmark results represent an MVP
operating check. Final Test, cross-product generalization and multi-user
isolation require separate evidence.

## Vultr CPU benchmark

The verified server reported Ubuntu 24.04.5, kernel 6.8.0-149, AMD EPYC Rome
(x86_64, 4 vCPUs, SSE4.1/4.2, AVX, AVX2, FMA, BMI1/2 and AES), 7.7 GiB
usable RAM and 180 GiB block storage with an ext4 root. Baseline RAM usage
was 439 MiB, with 7.3 GiB available. The existing persistent 8 GiB swapfile
was reused. The installed runtime occupied 7.4 GiB, and the archive plus
extraction occupied 3.6 GiB.

The table compares one cold and one warm request per process on the same
approved Step 17 development PCB in CPU FP32. The server logs confirmed the
explicit PyTorch thread counts. With OMP/MKL settings alone the wheel selected
two intra-op threads for all three settings. Ready time includes process spawn
through the first successful `/ready`. Peak RSS is the process high-water mark.
API read p95 is measured during warm inference through the loopback API.

| Intra-op and OMP/MKL threads | Ready (s) | Cold (s) | Warm (s) | Startup / inference peak RSS (GiB) | API read p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 22.91 | 10.21 | 10.39 | 3.13 / 3.16 | 3.48 |
| 3 | 21.40 | 9.04 | 9.30 | 3.09 / 3.12 | 3.26 |
| 4 | 19.89 | 7.03 | 6.97 | 3.09 / 3.12 | 6.13 |

The service uses four intra-op and OMP/MKL threads, one inter-op thread and one
Uvicorn worker. Four had the shortest measured inspection time. All 81
concurrent system API reads succeeded for that configuration, with a maximum
of 144 ms. A second inference received HTTP 429. Each process initialized the
predictors once.

With four threads, steady RSS at readiness was 2.24 GiB and 5.08 GiB RAM
remained available after inference. System swap usage was 780 KiB and the
application used zero swap. Average application CPU during warm inference was
3.10 core equivalents. Host CPU use and steal were 77.8% and 0.00%.

The actual inspection was `defective` with `complete` execution and two
ROIs. The Windows reference used the same original bundle and approved
image. Board and ROI decisions agreed. The maximum ROI coordinate difference
was 0.000031 px. Maximum raw and calibrated anomaly score differences were
approximately 0.0000134 and 0.00000154. The synthetic fixture also had
matching decisions on both platforms. Request-generated identifiers varied.
This measurement supports four vCPUs and 8 GB for the measured single-worker
MVP workload. Higher ROI counts and different inputs can change latency.

The original source Research Bundle ID is
`bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d`.
The remote operator probe exactly matched the pinned Linux profile and
passed NMS and ROI Align. The P0 predictors initialized and processed the
development image without a research Workspace or training corpus.

A Windows Edge browser verified the actual Vultr application over pinned SSH
with an isolated AppRoot. It exercised upload, submission tracking, ROI
overlay, review, history, dashboard metrics, and CSV and XLSX import and
export. A separate restart check verified four retained rows, the uploaded
image, one review, and a direct detail-route refresh. Public IPv4 HTTP
returned a 308 redirect. External IPv6 connections reached the staging ACME
challenge and the CA completed validation.

The running production service reached P0 readiness on the loopback socket.
A transient loopback Caddy listener with an explicitly trusted test CA
validated TLS hostname and chain checks, Basic Auth, an authenticated SPA and
API, the Host/Origin rules, header spoofing, traversal, private-file access
and upload limits. That listener and its CA were removed after the check.

## Public HTTPS acceptance (Step 20.1)

On 2026-12-02 UTC, Let's Encrypt still returned HTTP 429 for the shared
`kro.kr` registered-domain quota. Caddy obtained a public ZeroSSL certificate
through HTTP-01 before the Let's Encrypt fallback was enabled. Caddy was
reloaded after validating each configuration. The application process remained
running throughout.

| Check | Verified result |
| --- | --- |
| Certificate | Issuer `ZeroSSL ECC DV SSL CA 2`. Subject `CN=ict-bisang.kro.kr`. SAN `DNS:ict-bisang.kro.kr`. |
| Validity (UTC) | 2026-12-02 00:00:00 through 2027-03-02 23:59:59. |
| Public trust | TLS 1.3 with hostname and chain validation. The IPv4 client built the chain through `ZeroSSL ECC DV SSL CA 2` and `Sectigo Public Server Authentication Root E46` to `USERTrust ECC Certification Authority`. |
| IPv4 and IPv6 | Public HTTPS succeeded on both addresses. Three independent IPv6 probes verified the same leaf certificate and received HTTP 401. |
| HTTP redirect | IPv4 and external IPv6 requests returned HTTP 308 to the public HTTPS URL. |
| Basic Auth | Unauthenticated requests to the SPA, system API and model catalog returned HTTP 401. |
| Authenticated Edge | Dashboard, system status, direct navigation and refresh at `/results`, and reads of the inspections, products, processes and model APIs passed over public HTTPS. |
| P0 | The pre-authentication `/ready` response reported the expected bundle. One stateless request with the approved development image returned schema version 1, `defective`, `complete` and two ROIs in 7.64 s. Research-only and deployment eligibility flags were preserved. |
| Renewal | The running Caddy configuration uses automatic TLS with ZeroSSL first and Let's Encrypt second. Persistent ACME storage is present. A scheduled renewal has yet to occur. |

[External IPv6 HTTPS measurement](https://globalping.io/?measurement=2LEqJ5G4ovDG9rv2j00021c1Q) ·
[External IPv6 redirect measurement](https://globalping.io/?measurement=26DvUb1RufsZqwjcO00021c1R)

### Step 21 research normal replay

The Step 21 development gate withheld P1. The active application release
remains `2e33bcd8606e2c30cd70de4da071afc5fd09451f` and the Portable P0
bundle remains `88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613`.
The deployment branch baseline `535697b7a8a541bd71d5a9c0d16f67e2a940e45d`
includes subsequent HTTPS configuration and documentation. Step 21 verified
the public TLS and Basic Auth boundary and read the reported inspection
through a read-only SQLite connection. The withheld release required no
database backup, migration, service restart or rollback exercise. The
existing release and rollback procedure remains applicable. See the
[Step 21 metrics and release gate](gpu-training-pilot.md#v2-step-21-research-normal-decision-replay).
