"""Exercise lookup callers and behavior in a disposable FastAPI snapshot."""

import json
import os
from pathlib import Path
from platform import python_version

import jwt
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine


def run() -> dict:
    for key in ("SENTRY_DSN", "SMTP_HOST", "EMAILS_FROM_EMAIL", "FASTAPI_ENV"):
        os.environ.pop(key, None)
    os.environ.update({
        "API_V1_STR": "/api/v1",
        "DATABASE_URL": "postgresql+psycopg://fixture:unused@127.0.0.1:1/fixture",
        "PROJECT_NAME": "Lookup benchmark",
        "SECRET_KEY": "local-only-lookup-benchmark-key-2026",
        "FIRST_SUPERUSER": "fixture-admin@example.com",
        "FIRST_SUPERUSER_PASSWORD": "fixture-admin-example-password",
    })
    from app import crud
    from app.api.deps import get_db
    from app.core.config import settings
    from app.core.security import ALGORITHM
    from app.main import app
    from app.models import UserCreate

    if not Path(crud.__file__).resolve().is_relative_to(Path.cwd()):
        raise ValueError("Run the acceptance checks from the materialized backend snapshot.")

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)

    def session_override():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = session_override
    email, password = "fixture-existing@example.com", "fixture-existing-example-password"
    with Session(engine) as session:
        user = crud.create_user(session=session, user_create=UserCreate(email=email, password=password))
        account_id = str(user.id)
        for lookup in (crud.get_user_by_email, getattr(crud, "find_user_by_email", crud.get_user_by_email)):
            assert lookup(session=session, email=email).id == user.id
            assert lookup(session=session, email="fixture-missing@example.com") is None

    with TestClient(app) as client:
        prefix = "/api/v1"
        signup = client.post(f"{prefix}/users/signup", json={"email": email, "password": password})
        assert signup.status_code == 400 and "already exists" in signup.json()["detail"], signup.status_code
        new_email = "fixture-new@example.com"
        signup = client.post(f"{prefix}/users/signup", json={"email": new_email, "password": password})
        assert signup.status_code in {200, 201} and signup.json()["email"] == new_email, signup.status_code
        token_url = f"{prefix}/login/access-token"
        failed_login = client.post(token_url, data={"username": email, "password": "fixture-wrong-password"})
        assert failed_login.status_code == 400, failed_login.status_code
        login = client.post(token_url, data={"username": email, "password": password})
        assert login.status_code == 200, login.status_code
        claims = jwt.decode(login.json()["access_token"], settings.SECRET_KEY, algorithms=[ALGORITHM])
        assert claims["sub"] == account_id

    with Session(engine) as session:
        assert crud.get_user_by_email(session=session, email=new_email) is not None
    engine.dispose()
    return {"passed": True, "python": python_version(), "checks": [
        "lookup found existing email and returned no row for unknown email",
        "duplicate signup rejected and new signup persisted",
        "invalid login rejected and valid login issued a token for the expected account",
    ]}


if __name__ == "__main__":
    print(json.dumps(run()))
