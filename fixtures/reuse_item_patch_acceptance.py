"""Check the item-creation endpoint against a local SQLite database."""

import json

from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from fastapi_lookup_acceptance import run as check_lookup


def run() -> dict:
    check_lookup()
    from app import crud
    from app.api.deps import get_current_user, get_db
    from app.main import app
    from app.models import Item, UserCreate

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)

    def session_override():
        with Session(engine) as session:
            yield session

    with Session(engine) as session:
        owner = crud.create_user(
            session=session, user_create=UserCreate(email="reuse-owner@example.com", password="reuse-fixture-password")
        )
        owner_id = owner.id
    app.dependency_overrides[get_db] = session_override
    app.dependency_overrides[get_current_user] = lambda: owner
    response, error = None, None
    with TestClient(app) as client:
        try:
            response = client.post("/api/v1/items/", json={"title": "Reuse benchmark item"})
        except TypeError as exc:
            error = {"kind": type(exc).__name__, "message": str(exc)}
    with Session(engine) as session:
        items = session.exec(select(Item)).all()
        saved = len(items) == 1 and items[0].owner_id == owner_id and items[0].title == "Reuse benchmark item"
        response_matches = response is not None and response.status_code == 200 and saved and (
            response.json()["id"] == str(items[0].id) and response.json()["owner_id"] == str(owner_id)
        )
        result = {"passed": bool(response_matches), "status": response.status_code if response is not None else None,
                  "item_count": len(items), "owner_and_title_persisted": saved, "call_error": error}
    engine.dispose()
    return result


if __name__ == "__main__":
    print(json.dumps(run()))
