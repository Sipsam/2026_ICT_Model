"""Account lifecycle, password verification and server-side sessions."""

import hashlib
import re
import secrets
from dataclasses import dataclass, field
from threading import BoundedSemaphore
from time import time
from typing import Annotated

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, field_validator
from sqlalchemy import delete, func, insert, or_, select, update

from ..api.errors import APIError
from ..workspace import new_run_id
from .db.models import session, user
from .identity import AccountStatus, Actor, Role
from .repository import audit_event, one
from .schemas import now

TOKEN_PATTERN = re.compile(r"[0-9a-f]{64}")
USERNAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,31}")
PRESENT_PASSWORD = Annotated[SecretStr, Field(min_length=1, max_length=128)]
NEW_PASSWORD = Annotated[SecretStr, Field(min_length=15, max_length=128)]
DISPLAY_NAME = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=1)
HASH_SLOTS = BoundedSemaphore(2)


class AuthInput(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Login(AuthInput):
    username: str
    password: PRESENT_PASSWORD

    @field_validator("username")
    @classmethod
    def normalize(cls, value: str) -> str:
        if not USERNAME_PATTERN.fullmatch(value):
            raise ValueError("Use 3–32 ASCII letters, digits, dots, underscores or hyphens.")
        return value.lower()


class Registration(Login):
    display_name: DISPLAY_NAME
    password: NEW_PASSWORD

    @field_validator("display_name")
    @classmethod
    def printable(cls, value: str) -> str:
        if not value.isprintable():
            raise ValueError("Use a printable display name.")
        return value


class PasswordChange(AuthInput):
    current_password: PRESENT_PASSWORD
    new_password: NEW_PASSWORD


class PasswordReset(AuthInput):
    temporary_password: NEW_PASSWORD


class RoleAssignment(AuthInput):
    role: Role


class PublicAccount(BaseModel):
    id: str
    username: str
    display_name: str
    status: AccountStatus
    role: Role | None
    created_at: str
    updated_at: str
    approved_at: str | None
    approved_by: str | None
    last_login_at: str | None
    password_changed_at: str
    password_reset_required: bool


class SignedIn(PublicAccount):
    absolute_expiry: int


@dataclass(frozen=True)
class Principal:
    account: dict
    actor: Actor
    session_hash: str = field(repr=False)
    csrf_hash: str = field(repr=False)
    absolute_expiry: int


def token() -> str:
    return secrets.token_hex(32)


def valid_token(value: str | None) -> bool:
    return bool(value and TOKEN_PATTERN.fullmatch(value))


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def password_work(operation, *args):
    if not HASH_SLOTS.acquire(blocking=False):
        raise APIError("auth_busy", retry_after=1)
    try:
        return operation(*args)
    finally:
        HASH_SLOTS.release()


def check_password(encoded, password):
    try:
        return password_work(HASHER.verify, encoded, password.get_secret_value())
    except (InvalidHashError, VerificationError, UnicodeEncodeError):
        return False


def new_hash(password):
    value = password.get_secret_value()
    if len(value) < 15 or len(value) > 128 or not value.strip():
        raise APIError("invalid_password")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise APIError("invalid_password") from None
    return password_work(HASHER.hash, value)


def create_account(db, payload, request_id, *, bootstrap=False):
    encoded = new_hash(payload.password)
    with db.transaction(write=True) as conn:
        if bootstrap and conn.scalar(select(user.c.id).where(user.c.role == "admin").limit(1)):
            return None
        if conn.scalar(select(user.c.id).where(user.c.username == payload.username)):
            raise APIError("username_conflict")
        stamp = now()
        identity = new_run_id()
        account = dict(id=identity, username=payload.username, display_name=payload.display_name,
                       password_hash=encoded, created_at=stamp, updated_at=stamp, password_changed_at=stamp,
                       role="admin" if bootstrap else None, status="active" if bootstrap else "pending",
                       approved_at=stamp if bootstrap else None, approved_by=None)
        conn.execute(insert(user).values(**account))
        audit_event(conn, None, request_id, "bootstrap" if bootstrap else "register", "app_user", identity, {})
        return account


def _live_session(at):
    return (session.c.revoked_at.is_(None), session.c.idle_expiry > at, session.c.absolute_expiry > at)


def reap_sessions(db):
    with db.transaction(write=True) as conn:
        at = int(time())
        conn.execute(delete(session).where(or_(session.c.revoked_at.is_not(None),
                                              session.c.idle_expiry <= at, session.c.absolute_expiry <= at)))


def revoke(conn, condition):
    conn.execute(update(session).where(condition, session.c.revoked_at.is_(None)).values(revoked_at=int(time())))


def _session_account(conn, hashed, at):
    query = (select(user, session.c.csrf_hash, session.c.last_activity, session.c.absolute_expiry)
             .join(session, user.c.id == session.c.user_id)
             .where(session.c.token_hash == hashed, user.c.status == "active", *_live_session(at)))
    return conn.execute(query).mappings().one_or_none()


def authenticate(db, raw_token, request_id, *, touch=True):
    if not valid_token(raw_token):
        return None
    hashed = digest(raw_token)
    at = int(time())
    with db.transaction() as conn:
        row = _session_account(conn, hashed, at)
    if row is None:
        return None
    if touch and row["last_activity"] < at - min(30, db.settings.session_idle_seconds // 4):
        with db.transaction(write=True) as conn:
            row = _session_account(conn, hashed, at)
            if row is None:
                return None
            conn.execute(update(session).where(session.c.token_hash == hashed, session.c.last_activity < at)
                         .values(last_activity=at, idle_expiry=min(at + db.settings.session_idle_seconds,
                                                                  row["absolute_expiry"])))
    account = PublicAccount.model_validate(row).model_dump()
    return Principal(account, Actor(row["id"], row["role"], row["display_name"], request_id),
                     hashed, row["csrf_hash"], row["absolute_expiry"])


def login(db, payload, previous_token, dummy_hash, request_id):
    with db.transaction() as conn:
        row = conn.execute(select(user).where(user.c.username == payload.username)).mappings().one_or_none()
    encoded = row["password_hash"] if row is not None else dummy_hash
    verified = check_password(encoded, payload.password)
    if row is None or not verified:
        # Never store an unverified username, password, source address or arbitrary request body.
        with db.transaction(write=True) as conn:
            audit_event(conn, None, request_id, "login", "authentication", "-", {}, outcome="denied")
        raise APIError("invalid_credentials")
    replacement = new_hash(payload.password) if HASHER.check_needs_rehash(encoded) else encoded
    with db.transaction(write=True) as conn:
        account = dict(one(conn, user, user.c.id == row["id"]))
        if account["password_hash"] != encoded:
            raise APIError("invalid_credentials")
        if account["status"] != "active":
            raise APIError("account_" + account["status"])
        at = int(time())
        absolute = at + db.settings.session_absolute_seconds
        raw_token, csrf = token(), token()
        if valid_token(previous_token):
            revoke(conn, session.c.token_hash == digest(previous_token))
        # Limit residual live sessions when browsers are lost or cookies are cleared.
        older = (select(session.c.token_hash).where(session.c.user_id == row["id"], *_live_session(at))
                 .order_by(session.c.created_at.desc(), session.c.token_hash).offset(9))
        revoke(conn, session.c.token_hash.in_(older))
        conn.execute(insert(session).values(token_hash=digest(raw_token), csrf_hash=digest(csrf),
                     user_id=row["id"], created_at=at, last_activity=at, absolute_expiry=absolute,
                     idle_expiry=min(absolute, at + db.settings.session_idle_seconds)))
        account["last_login_at"] = now()
        conn.execute(update(user).where(user.c.id == row["id"]).values(last_login_at=account["last_login_at"],
                                                                     password_hash=replacement))
        actor = Actor(account["id"], account["role"], account["display_name"], request_id)
        audit_event(conn, actor, request_id, "login", "app_user", actor.id, {})
    return SignedIn(**account, absolute_expiry=absolute), raw_token, csrf


def require_current(conn, principal, *, admin=False, allow_reset=False):
    row = _session_account(conn, principal.session_hash, int(time()))
    if row is None:
        raise APIError("authentication_required")
    if (admin and row["role"] != "admin") or (row["password_reset_required"] and not allow_reset):
        raise APIError("permission_denied")
    return row


def logout(db, principal):
    with db.transaction(write=True) as conn:
        revoke(conn, session.c.token_hash == principal.session_hash)
        actor = principal.actor
        audit_event(conn, actor, actor.request_id, "logout", "app_user", actor.id, {})


def change_password(db, principal, payload):
    with db.transaction() as conn:
        old = require_current(conn, principal, allow_reset=True)["password_hash"]
    if not check_password(old, payload.current_password):
        raise APIError("password_verification_failed")
    if payload.current_password == payload.new_password:
        raise APIError("invalid_password")
    encoded = new_hash(payload.new_password)
    with db.transaction(write=True) as conn:
        row = require_current(conn, principal, allow_reset=True)
        if row["password_hash"] != old:
            raise APIError("authentication_required")
        _replace_password(conn, row["id"], encoded, temporary=False)
        actor = principal.actor
        audit_event(conn, actor, actor.request_id, "password_change", "app_user", actor.id, {})


def _replace_password(conn, identity, encoded, *, temporary):
    stamp = now()
    conn.execute(update(user).where(user.c.id == identity).values(password_hash=encoded,
                 password_changed_at=stamp, updated_at=stamp, password_reset_required=temporary))
    revoke(conn, session.c.user_id == identity)


def administer(db, principal, identity, action, *, role=None, password=None):
    # BEGIN IMMEDIATE serializes the active-admin count and write, even between concurrent requests.
    encoded = new_hash(password) if action == "password_reset" else None
    with db.transaction(write=True) as conn:
        require_current(conn, principal, admin=True)
        row = dict(one(conn, user, user.c.id == identity))
        status, old_role = row["status"], row["role"]
        stamp = now()
        actor = principal.actor
        transitions = {
            "approve": ("pending", {"status": "active", "role": role, "approved_at": stamp, "approved_by": actor.id}),
            "reject": ("pending", {"status": "rejected"}),
            "disable": ("active", {"status": "disabled"}),
            "enable": ("disabled", {"status": "active"}),
            "role_change": ("active", {"role": role}),
        }
        changes = {}
        if action in transitions:
            required, changes = transitions[action]
            if status != required:
                raise APIError("account_conflict")
            if status == "active" and old_role == "admin" and (
                changes.get("status") == "disabled" or changes.get("role", old_role) != "admin"
            ):
                count = conn.scalar(select(func.count()).select_from(user)
                                    .where(user.c.role == "admin", user.c.status == "active"))
                if count <= 1:
                    raise APIError("last_administrator")
            if all(row[key] == value for key, value in changes.items()):
                return row
            changes["updated_at"] = stamp
            conn.execute(update(user).where(user.c.id == identity).values(**changes))
        elif action == "password_reset":
            if status != "active" or identity == actor.id:
                raise APIError("account_conflict")
            _replace_password(conn, identity, encoded, temporary=True)
            changes = {"password_reset_required": True, "password_changed_at": stamp, "updated_at": stamp}
        elif action != "revoke_sessions":
            raise ValueError("Unknown account action.")
        revoke(conn, session.c.user_id == identity)
        details = {key: changes[key] for key in ("status", "role") if key in changes}
        if action == "role_change":
            details["previous_role"] = old_role
        audit_event(conn, actor, actor.request_id, action, "app_user", identity, details)
        return {**row, **changes}
