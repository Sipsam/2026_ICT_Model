"""Closed-by-default authorization for both integrated API namespaces."""

import hmac
import ipaddress
from threading import Lock
from time import monotonic

from starlette.routing import compile_path

from ..api.errors import APIError
from ..api.settings import SAFE_METHODS
from . import accounts

PREFIX = "/api/v1"
PUBLIC_AUTH = {("GET", "/auth/csrf"), ("POST", "/auth/register"), ("POST", "/auth/login")}
RESET_ALLOWED = {("GET", "/auth/me"), ("POST", "/auth/logout"), ("POST", "/auth/change-password")}
READ = frozenset({"admin", "reviewer", "operator", "viewer"})
INFER = frozenset({"admin", "reviewer", "operator"})
IMPORT = frozenset({"admin", "operator"})
REVIEW = frozenset({"admin", "reviewer"})
ADMIN = frozenset({"admin"})

APPLICATION_PERMISSIONS = {
    **{("GET", path): READ for path in (
        "/products", "/products/{id}", "/processes", "/processes/{id}", "/inspection-submissions/{id}",
        "/inspections", "/inspections/{id}", "/inspections/{id}/image", "/inspections/{id}/reviews",
        "/dashboard", "/defect-types", "/analytics", "/system",
    )},
    **{("POST", path): ADMIN for path in ("/products", "/processes")},
    **{("PATCH", path): ADMIN for path in ("/products/{id}", "/processes/{id}")},
    ("POST", "/inspection-submissions"): INFER,
    ("POST", "/inspections/{id}/reviews"): REVIEW,
    ("GET", "/imports/{id}"): IMPORT,
    **{("POST", path): IMPORT for path in ("/imports", "/imports/{id}/preview", "/imports/{id}/commit")},
    **{("GET", f"/exports/inspections.{extension}"): REVIEW for extension in ("csv", "xlsx")},
    **dict.fromkeys(RESET_ALLOWED, READ),
    ("GET", "/admin/users"): ADMIN,
    ("GET", "/admin/users/{id}"): ADMIN,
    ("GET", "/admin/audit-logs"): ADMIN,
    ("PATCH", "/admin/users/{id}"): ADMIN,
    **{("POST", f"/admin/users/{{id}}/{action}"): ADMIN for action in (
        "approve", "reject", "disable", "enable", "revoke-sessions", "reset-password",
    )},
}
MODEL_PERMISSIONS = {
    ("GET", "/v1/models"): READ,
    ("POST", "/v1/predictions"): INFER,
    ("POST", "/v1/predictions/batch"): INFER,
}
ROUTES = tuple(
    (method, compile_path(path)[0], roles)
    for (method, path), roles in {
        **{(method, PREFIX + path): roles for (method, path), roles in APPLICATION_PERMISSIONS.items()},
        **MODEL_PERMISSIONS,
    }.items()
)


def namespace(path):
    return any(path == prefix or path.startswith(prefix + "/") for prefix in ("/api", "/v1"))


def cookie_name(secure, kind):
    return ("__Host-" if secure else "") + "ict-" + kind


def cookie(request, kind):
    return request.cookies.get(cookie_name(request.state.secure_cookies, kind))


def cookie_options(secure):
    return dict(httponly=True, secure=secure, samesite="strict", path="/")


def set_cookie(request, response, kind, value, age):
    secure = request.state.secure_cookies
    response.set_cookie(cookie_name(secure, kind), value, max_age=age, **cookie_options(secure))


def clear_cookies(request, response):
    secure = request.state.secure_cookies
    for kind in ("session", "csrf"):
        response.delete_cookie(cookie_name(secure, kind), **cookie_options(secure))


def csrf_matches(value, principal):
    return accounts.valid_token(value) and (
        principal is None or hmac.compare_digest(accounts.digest(value), principal.csrf_hash)
    )


def check_csrf(request, principal):
    value = cookie(request, "csrf")
    headers = request.headers.getlist("x-csrf-token")
    if (not csrf_matches(value, principal) or len(headers) != 1 or not accounts.valid_token(headers[0])
            or not hmac.compare_digest(value, headers[0])):
        raise APIError("csrf_required")


def authorize(request, *, secure):
    path, method = request.scope["path"], request.method
    key = method, path.removeprefix(PREFIX)
    ready = path == "/ready"
    if not ready and not namespace(path):
        return
    state = getattr(request.app.state, "application", None)
    if state is None:
        if ready:
            return
        raise APIError("storage_unavailable")
    request.state.secure_cookies = secure
    request.state.principal = principal = accounts.authenticate(
        state.db, cookie(request, "session"), request.state.request_id,
        touch=not ready and path not in (PREFIX + "/auth/me", PREFIX + "/auth/csrf", PREFIX + "/system")
        and not path.startswith(PREFIX + "/inspection-submissions/"),
    )
    if ready:
        return
    is_public = path.startswith(PREFIX + "/") and key in PUBLIC_AUTH
    if not is_public:
        if principal is None:
            raise APIError("authentication_required")
        roles = next((roles for verb, pattern, roles in ROUTES if method == verb and pattern.fullmatch(path)), None)
        if roles is None:
            raise APIError("not_found")
        if principal.actor.role not in roles:
            raise APIError("permission_denied")
        if principal.account["password_reset_required"] and key not in RESET_ALLOWED:
            raise APIError("password_change_required")
        request.state.actor = principal.actor
    if method not in SAFE_METHODS:
        check_csrf(request, principal)


def source(request):
    # Caddy replaces this header after the trusted loopback proxy check.
    if request.state.secure_cookies:
        header = request.headers.getlist("x-ict-client-ip")
        if len(header) == 1:
            try:
                address = ipaddress.ip_address(header[0])
                if isinstance(address, ipaddress.IPv6Address):
                    return str(ipaddress.ip_network((address, 64), strict=False))
                return str(address)
            except ValueError:
                pass
        return "proxy"
    return request.client.host


class AuthLimits:
    """Bounded memory. Fixed windows restart with the single application worker."""

    WINDOW = 300
    RULES = {
        "register": (8, 4, 160),
        "login": (40, 12, 600),
        "password_change": (25, 8, 200),
        "password_reset": (25, 8, 200),
    }

    def __init__(self):
        self._lock = Lock()
        self._expiry = 0
        self._counts: dict[tuple[str, str, str], int] = {}

    def check(self, operation, peer, account):
        budgets = self.RULES[operation]
        keys = ((operation, "peer", peer), (operation, "account", account), (operation, "global", ""))
        with self._lock:
            stamp = int(monotonic())
            if stamp >= self._expiry:
                self._counts.clear()
                self._expiry = stamp + self.WINDOW
            if any(self._counts.get(key, 0) >= limit for key, limit in zip(keys, budgets, strict=True)):
                raise APIError("auth_rate_limited", retry_after=max(1, self._expiry - stamp))
            for key in keys:
                self._counts[key] = self._counts.get(key, 0) + 1
