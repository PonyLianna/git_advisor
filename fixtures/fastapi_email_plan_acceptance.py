"""Exercise the pinned FastAPI email-availability contract against disposable SQLite."""

import json
import os
from pathlib import Path
from platform import python_version
from uuid import UUID


def run() -> dict:
    os.environ.update({"ENVIRONMENT": "local", "API_V1_STR": "/api/v1",
                       "PROJECT_NAME": "Email availability pilot", "POSTGRES_SERVER": "127.0.0.1",
                       "POSTGRES_PORT": "1", "POSTGRES_USER": "fixture", "POSTGRES_PASSWORD": "fixture-unused",
                       "POSTGRES_DB": "fixture", "FIRST_SUPERUSER": "fixture-admin@example.com",
                       "FIRST_SUPERUSER_PASSWORD": "fixture-admin-password",
                       "SECRET_KEY": "local-stage-three-fixture-secret-key"})
    for key in ("SMTP_HOST", "EMAILS_FROM_EMAIL", "SENTRY_DSN"):
        os.environ.pop(key, None)

    import jwt
    from fastapi.testclient import TestClient
    from sqlalchemy.pool import StaticPool
    from sqlmodel import Session, SQLModel, create_engine

    from app import crud
    from app.api.deps import get_db
    from app.core.config import settings
    from app.core.security import ALGORITHM
    from app.main import app
    from app.models import User, UserCreate

    if not Path(crud.__file__).resolve().is_relative_to(Path.cwd() / "app"):
        raise ValueError("Run from the backend of the pinned checkout.")
    assert not settings.emails_enabled

    owner_email = "fixture-owner@example.com"
    other_email = "fixture-other@example.com"
    admin_email = "fixture-admin@example.com"
    signup_email = "fixture-signup@example.com"
    profile_email = "fixture-updated@example.com"
    password = "local-fixture-password"
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    class SQLiteSession(Session):
        def get(self, entity, ident, **kwargs):
            # This snapshot passes the JWT subject as text to its PostgreSQL session.
            if entity is User and isinstance(ident, str):
                ident = UUID(ident)
            return super().get(entity, ident, **kwargs)

    def session_override():
        with SQLiteSession(engine) as session:
            yield session

    app.dependency_overrides[get_db] = session_override
    try:
        SQLModel.metadata.create_all(engine)
        with Session(engine) as session:
            owner = crud.create_user(session=session, user_create=UserCreate(email=owner_email, password=password))
            owner_id = str(owner.id)
            crud.create_user(session=session, user_create=UserCreate(email=other_email, password=password))
            crud.create_user(session=session, user_create=UserCreate(email=admin_email, password=password, is_superuser=True))
            assert crud.get_user_by_email(session=session, email=owner_email).id == owner.id
            assert crud.get_user_by_email(session=session, email="Fixture-owner@example.com") is None

        prefix = settings.API_V1_STR
        with TestClient(app) as client:
            token_path = f"{prefix}/login/access-token"
            invalid = client.post(token_path, data={"username": owner_email, "password": "wrong-password"})
            assert invalid.status_code == 400 and invalid.json()["detail"] == "Incorrect email or password"

            def login(email: str) -> tuple[str, dict]:
                response = client.post(token_path, data={"username": email, "password": password})
                assert response.status_code == 200, response.status_code
                token = response.json()["access_token"]
                return token, jwt.decode(token, settings.SECRET_KEY, algorithms=[ALGORITHM])

            owner_token, claims = login(owner_email)
            assert claims["sub"] == owner_id
            owner_auth = {"Authorization": f"Bearer {owner_token}"}
            admin_token, _ = login(admin_email)
            admin_auth = {"Authorization": f"Bearer {admin_token}"}

            signup = f"{prefix}/users/signup"
            payload = {"email": signup_email, "password": password}
            created = client.post(signup, json=payload)
            assert created.status_code == 200 and created.json()["email"] == signup_email
            signup_id = created.json()["id"]
            duplicate = client.post(signup, json=payload)
            assert duplicate.status_code == 400
            assert duplicate.json()["detail"] == "The user with this email already exists in the system"

            profile = f"{prefix}/users/me"
            same = client.patch(profile, json={"email": owner_email}, headers=owner_auth)
            assert same.status_code == 200 and same.json()["email"] == owner_email
            conflict = client.patch(profile, json={"email": other_email}, headers=owner_auth)
            assert conflict.status_code == 409 and conflict.json()["detail"] == "User with this email already exists"
            still_owner = client.get(profile, headers=owner_auth)
            assert still_owner.status_code == 200 and still_owner.json()["email"] == owner_email
            updated = client.patch(profile, json={"email": profile_email}, headers=owner_auth)
            assert updated.status_code == 200 and updated.json()["email"] == profile_email

            admin_create = client.post(f"{prefix}/users/", json=payload, headers=admin_auth)
            assert admin_create.status_code == 400
            assert admin_create.json()["detail"] == "The user with this email already exists in the system."
            admin_update = f"{prefix}/users/{signup_id}"
            same_admin = client.patch(admin_update, json={"email": signup_email}, headers=admin_auth)
            assert same_admin.status_code == 200 and same_admin.json()["email"] == signup_email
            conflict_admin = client.patch(admin_update, json={"email": profile_email}, headers=admin_auth)
            assert conflict_admin.status_code == 409 and conflict_admin.json()["detail"] == "User with this email already exists"

        with Session(engine) as session:
            assert crud.get_user_by_email(session=session, email=owner_email) is None
            assert str(crud.get_user_by_email(session=session, email=profile_email).id) == owner_id
            assert str(crud.get_user_by_email(session=session, email=signup_email).id) == signup_id
    finally:
        app.dependency_overrides.pop(get_db)
        engine.dispose()

    return {"passed": True, "python": python_version(), "checks": [
        "Lookup remains exact.", "Signup creates one row and preserves the duplicate response.",
        "Profile keeps its own email, rejects a conflict, and persists an unused email.",
        "Admin create and update preserve duplicate and self-email behavior.",
        "Real sign-in verifies the password and issues a token for the expected account.",
    ]}


if __name__ == "__main__":
    print(json.dumps(run()))
