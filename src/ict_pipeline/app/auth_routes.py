"""Authentication, account administration, and sanitized audit projections."""

import json
from datetime import datetime
from time import time
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy import or_, select

from ..api.errors import APIError
from ..api.schemas import ErrorResponse
from . import access, accounts, repository
from .accounts import PasswordChange, PasswordReset, PublicAccount, Registration, RoleAssignment, SignedIn
from .db.models import audit, user
from .identity import AccountStatus, Role
from .routes import ApplicationRoute, Cursor, Limit
from .schemas import Page, require_timestamp, utc


class AuthRoute(ApplicationRoute):
    body_limit = 8192


class Csrf(BaseModel):
    csrf_token: str


class RegistrationStatus(BaseModel):
    status: AccountStatus


class AuditEvent(BaseModel):
    id: str
    created_at: str
    actor_user_id: str | None
    actor_role: Role | None
    actor_id: str
    action: str
    entity_kind: str
    entity_id: str
    outcome: str | None
    details: dict[str, str | int | bool | None]


def audit_projection(row):
    details = json.loads(row["details_json"])
    # Only structured fields written by the application are visible. Legacy free text remains in SQLite.
    allowed = {
        "approve": ("role", "status"), "reject": ("status",), "disable": ("status",), "enable": ("status",),
        "role_change": ("role", "previous_role"), "review": ("revision",),
        "review_revision": ("revision",), "commit": ("imported_count", "duplicate_count"),
        "submit": ("item_count",), "export": ("format",), "update": ("active",),
    }
    return AuditEvent(**row, details={key: details[key] for key in allowed.get(row["action"], ())
                                      if key in details and type(details[key]) in (str, int, bool)})


def install_auth_routes(app):
    router = APIRouter(prefix=access.PREFIX, route_class=AuthRoute,
                       responses={status: {"model": ErrorResponse}
                                  for status in (401, 403, 404, 408, 409, 413, 422, 429, 503)})

    def database(request):
        return request.app.state.application.db

    def limit(request, operation, subject):
        request.app.state.application.auth_limits.check(operation, access.source(request), subject)

    @router.get("/auth/csrf", tags=["authentication"])
    def csrf(request: Request, response: Response) -> Csrf:
        principal = request.state.principal
        value = access.cookie(request, "csrf")
        if not access.csrf_matches(value, principal):
            if principal is not None:
                # A session without its matching CSRF cookie has to authenticate again.
                access.clear_cookies(request, response)
            value = accounts.token()
            access.set_cookie(request, response, "csrf", value, 900)
        return Csrf(csrf_token=value)

    @router.post("/auth/register", status_code=201, tags=["authentication"])
    def register(request: Request, payload: Registration) -> RegistrationStatus:
        limit(request, "register", payload.username)
        accounts.create_account(database(request), payload, request.state.request_id)
        return RegistrationStatus(status="pending")

    @router.post("/auth/login", tags=["authentication"])
    def login(request: Request, response: Response, payload: accounts.Login) -> SignedIn:
        limit(request, "login", payload.username)
        account, raw, csrf_value = accounts.login(
            database(request), payload, access.cookie(request, "session"),
            request.app.state.application.dummy_hash, request.state.request_id,
        )
        remaining = max(1, account.absolute_expiry - int(time()))
        access.set_cookie(request, response, "session", raw, remaining)
        access.set_cookie(request, response, "csrf", csrf_value, remaining)
        return account

    @router.get("/auth/me", tags=["authentication"])
    def me(request: Request) -> SignedIn:
        principal = request.state.principal
        return SignedIn(**principal.account, absolute_expiry=principal.absolute_expiry)

    @router.post("/auth/logout", status_code=204, response_class=Response, tags=["authentication"])
    def logout(request: Request, response: Response) -> None:
        accounts.logout(database(request), request.state.principal)
        access.clear_cookies(request, response)

    @router.post("/auth/change-password", status_code=204, response_class=Response, tags=["authentication"])
    def change_password(request: Request, response: Response, payload: PasswordChange) -> None:
        principal = request.state.principal
        limit(request, "password_change", principal.actor.id)
        accounts.change_password(database(request), principal, payload)
        access.clear_cookies(request, response)

    @router.get("/admin/users", tags=["administration"])
    def list_users(request: Request, status: AccountStatus | None = None,
                   search: Annotated[str, Query(max_length=128)] = "",
                   cursor: Cursor = None, limit: Limit = None) -> Page[PublicAccount]:
        query = select(user)
        if status:
            query = query.where(user.c.status == status)
        if search:
            query = query.where(or_(user.c.username.contains(search.lower(), autoescape=True),
                                    user.c.display_name.contains(search, autoescape=True)))
        db = database(request)
        with db.transaction() as conn:
            return repository.page(conn, query, (user.c.username, user.c.id), cursor, limit or db.settings.page_size,
                                   {"status": status, "search": search}, row_key=PublicAccount.model_validate)

    @router.get("/admin/users/{id}", tags=["administration"])
    def get_user(request: Request, id: UUID) -> PublicAccount:
        with database(request).transaction() as conn:
            return PublicAccount.model_validate(repository.one(conn, user, user.c.id == str(id)))

    def administer(request, identity, action, **kwargs):
        row = accounts.administer(database(request), request.state.principal, str(identity), action, **kwargs)
        return PublicAccount.model_validate(row)

    @router.post("/admin/users/{id}/approve", tags=["administration"])
    def approve(request: Request, id: UUID, payload: RoleAssignment) -> PublicAccount:
        return administer(request, id, "approve", role=payload.role)

    @router.patch("/admin/users/{id}", tags=["administration"])
    def change_role(request: Request, id: UUID, payload: RoleAssignment) -> PublicAccount:
        return administer(request, id, "role_change", role=payload.role)

    def add_action(path, action):
        def execute(request: Request, id: UUID) -> PublicAccount:
            return administer(request, id, action)

        router.add_api_route("/admin/users/{id}/" + path, execute, methods=["POST"], name=action,
                             tags=["administration"])

    for path, action in (("reject", "reject"), ("disable", "disable"), ("enable", "enable"),
                         ("revoke-sessions", "revoke_sessions")):
        add_action(path, action)

    @router.post("/admin/users/{id}/reset-password", tags=["administration"])
    def reset_password(request: Request, id: UUID, payload: PasswordReset) -> PublicAccount:
        limit(request, "password_reset", str(id))
        return administer(request, id, "password_reset", password=payload.temporary_password)

    @router.get("/admin/audit-logs", tags=["administration"])
    def list_audit(request: Request, actor: UUID | None = None,
                   action: Annotated[str | None, Query(max_length=64)] = None,
                   since: datetime | None = None, until: datetime | None = None,
                   cursor: Cursor = None, limit: Limit = None) -> Page[AuditEvent]:
        filters = {"actor": str(actor) if actor else None, "action": action, "since": None, "until": None}
        try:
            for key, value in (("since", since), ("until", until)):
                if value is not None:
                    filters[key] = utc(require_timestamp(value))
            if filters["since"] and filters["until"] and filters["since"] >= filters["until"]:
                raise ValueError
        except (ValueError, OverflowError):
            raise APIError("invalid_date_range") from None
        columns = audit.c
        query = select(audit)
        for key, condition in (("actor", columns.actor_user_id.__eq__), ("action", columns.action.__eq__),
                               ("since", columns.created_at.__ge__), ("until", columns.created_at.__lt__)):
            if filters[key] is not None:
                query = query.where(condition(filters[key]))
        db = database(request)
        with db.transaction() as conn:
            return repository.page(conn, query, (columns.created_at, columns.id), cursor,
                                   limit or db.settings.page_size, filters, descending=True,
                                   row_key=audit_projection)

    app.include_router(router)
