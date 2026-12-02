# Integrated application authentication

The React application and FastAPI share an origin. Pass `--app-root` to
enable the integrated API and its mandatory session checks. Public HTTPS
also requires the existing loopback proxy token, exact Host and same-origin
Origin checks. Caddy terminates TLS and replaces the client address header
with the direct peer address. Loopback HTTP uses separate, non-Secure
cookie names. Treat loopback clients and other local services on the same
host as trusted. Running the model API without an application root retains
the existing research API contract and must be kept on an approved local
interface.

## First launch and account administration

Stop the integrated service before offline database setup. Use the same
application root for the migration, bootstrap and serving commands.

```powershell
ict app db upgrade --app-root D:/ICT_AppData
ict app auth bootstrap-admin --app-root D:/ICT_AppData --username ict-admin --display-name "ICT Administrator"
```

The bootstrap prompts for a hidden password and confirmation. For controlled
automation, `--password-stdin` reads one secret line from a private pipe.
A running service owns the root lock. Repeating bootstrap with an existing
administrator leaves that account intact. There is no network bootstrap route.

People register at `/register`, enter an ASCII username and display name,
and wait for approval. Usernames use 3–32 ASCII letters, digits, dots,
underscores or hyphens and start with a letter or digit. The server stores
them in lowercase and checks uniqueness in SQLite. Registration collects
no email address. Administrators approve with a role or reject, and can
disable, re-enable, change roles and revoke sessions for existing accounts.
SQLite serializes administrator status and role changes to preserve at
least one active administrator. Account identities remain available for
audit and review attribution.

Use `/profile` to change a password. If an account requires recovery, an
administrator verifies the account holder by the organization's established
procedure, sets an independently generated temporary password in user
management, and shares it through an approved private channel. The account
holder signs in and replaces the temporary password before accessing
business data. Reset and change revoke the account's current sessions.

## Password, sessions and request protection

New passwords accept 15–128 characters, including spaces within a passphrase.
Argon2id uses random per-password salts with 64 MiB, 3 iterations and one lane.
The service permits two parallel hashing operations and can rehash at login
if configured parameters change. Password input, hashes and raw session
values are excluded from JSON output and audit records.

Sessions use 256-bit opaque random values. SQLite stores SHA-256 digests,
user ID, activity, idle and absolute deadlines, and revocation time. Login
rotates the token and expires the oldest sessions beyond ten per account.
The default idle lifetime is 30 minutes and the default absolute lifetime
is 12 hours. Set `ICT_APP_SESSION_IDLE_SECONDS` and
`ICT_APP_SESSION_ABSOLUTE_SECONDS` in the server environment to configure
these values. Background status and submission polling do not renew idle
time. Cleanup reaps expired and revoked rows at startup and hourly.
Logout revokes the session and clears its cookies. Password, role and
status changes invalidate existing sessions when applicable.

HTTPS cookies are host-only, prefixed with `__Host-`, Secure, HttpOnly,
SameSite=Strict and scoped to `/`. Login and mutation calls require the
exact same-origin Origin and an `X-CSRF-Token` matching the HttpOnly CSRF
cookie. Call `GET /api/v1/auth/csrf` to obtain that separate token. After
login it must also match the digest associated with the server-side session.
Use browser cookies for the session and keep the CSRF value in memory.
Business and authentication responses use `Cache-Control: no-store`.

The single worker tracks five-minute fixed windows. Registration permits
8 requests per peer, 4 per username and 160 globally. Login permits 40 per
peer, 12 per username and 600 globally. Password change and reset each
permit 25 per peer, 8 per subject and 200 globally. IPv6 peers are grouped
by /64. The counters are process-local and clear on restart. Limits return
429 with Retry-After. The service uses the same invalid-credentials response
for incorrect passwords and missing accounts. Account status is disclosed
on login only after password verification. Registration returns conflict
for an existing canonical username.

## Permission inventory

All active accounts in this single organization can read the shared inspection
records. Permission checks run before parsing uploads or allocating inference.

| Capability | Admin | Reviewer | Operator | Viewer |
| --- | --- | --- | --- | --- |
| Read dashboard, history, evidence, image, reviews, analytics, catalogs, submission status, system and model info | Yes | Yes | Yes | Yes |
| Submit inspections or call stateless model inference | Yes | Yes | Yes | |
| Upload, view, preview and commit spreadsheet imports | Yes | | Yes | |
| Save or revise final judgments and export CSV or XLSX | Yes | Yes | | |
| Create or update products and processes, manage users and read the audit log | Yes | | | |

The explicit inventory is enforced by [access.py](../src/ict_pipeline/app/access.py)
and compared against OpenAPI by the authorization regression tests. Public API
routes are `POST /api/v1/auth/register`, `POST /api/v1/auth/login` and
`GET /api/v1/auth/csrf`. The remaining auth routes are `GET /auth/me`,
`POST /auth/logout` and `POST /auth/change-password` under `/api/v1`.
`/health` and anonymous `/ready` provide basic health and readiness.
Anonymous readiness sets `bundle_id` and `error` to null. Use an eligible
signed-in session to read model details from `GET /v1/models`. Public HTTPS disables the interactive
documentation and schema routes. The SPA and allowlisted static assets
are public so users can load the login page.

## Attribution and audit

Alembic revision `0002_authentication` creates the account and session
tables and adds nullable account references to submission, import,
inspection, review and audit records. Existing rows retain their evidence,
review revisions, display labels and audit details. A missing account ID
distinguishes a historical display label from an authenticated user.

The job captures its submitter when the request is accepted. Human reviews
capture the signed-in account ID, its display name at review time and the
previous revision. The review transaction still checks expected revision
and appends the judgment separately from AI evidence. A committed spreadsheet
records both the uploader and the confirmer. Product and process changes,
exports and account operations also record an audit event.

The admin audit screen pages and filters recorded events. It exposes a
structured subset of event metadata. Old review notes, names, arbitrary
audit payloads and authentication material are excluded from audit details.
Audit rows remain in the application database and its backups. They have
no automatic retention schedule, deletion API or tamper-evident signature.

[P0 and inspection semantics](inspection-interface.md) ·
[SQLite storage](inspection-database.md) ·
[HTTPS migration and rollback](linux-mvp-deployment.md#update-backup-and-rollback)
