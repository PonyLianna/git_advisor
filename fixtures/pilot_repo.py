import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
from textwrap import dedent


def build(root: Path) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=False)
    revisions = {}

    def git(*args: str) -> str:
        date = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=len(revisions))).isoformat()
        env = os.environ | {
            "GIT_AUTHOR_NAME": "Graph Fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
            "GIT_COMMITTER_NAME": "Graph Fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
            "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date,
        }
        process = subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", *args],
                                 env=env, check=True, capture_output=True, text=True, encoding="utf-8")
        return process.stdout.strip()

    def write(path: str, source: str) -> None:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dedent(source).lstrip("\n"), encoding="utf-8", newline="\n")

    def replace(path: str, old: str, new: str) -> None:
        source = (root / path).read_text(encoding="utf-8")
        assert old in source, (path, old)
        write(path, source.replace(old, new))

    def commit(name: str, message: str) -> None:
        git("add", "--all")
        git("-c", "commit.gpgsign=false", "commit", "--quiet", "-m", message)
        revisions[name] = git("rev-parse", "HEAD")

    git("init", "--quiet", "--initial-branch=main")
    write("README.md", "# Customer sync\n\nSee the [sync guide](docs/customer-sync.md).\n")
    write("docs/customer-sync.md", """
        # CRM customer sync guide

        Fetch CRM contacts through the [sync service](../backend/app/service.py).
        The [customer endpoint](../backend/app/routes.py) calls the service.
        The service writes through `save_customer` in the repository.
    """)
    write("backend/app/main.py", """
        from fastapi import FastAPI
        from app.routes import router

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/customers")
    """)
    write("backend/app/routes.py", """
        from fastapi import APIRouter
        from app.service import sync_customer

        router = APIRouter()

        @router.post("/sync")
        def sync_endpoint():
            return sync_customer()
    """)
    write("backend/app/service.py", """
        from app.repository import save_customer

        def sync_customer():
            return save_customer("demo")
    """)
    write("backend/app/repository.py", """
        from app.models import Customer

        def save_customer(name):
            return Customer(name=name)
    """)
    write("backend/app/models.py", """
        from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

        class Base(DeclarativeBase):
            pass

        class Customer(Base):
            __tablename__ = "customers"
            id: Mapped[int] = mapped_column(primary_key=True)
            name: Mapped[str] = mapped_column()
    """)
    write("frontend/src/api.ts", """
        export function sendCustomerSync() {
          return fetch("/api/v1/customers/sync", { method: "POST" });
        }
    """)
    write("frontend/src/screen.tsx", """
        import { sendCustomerSync } from "./api";

        export function CustomerScreen() {
          return <button onClick={() => sendCustomerSync()}>Sync customer</button>;
        }
    """)
    commit("initial", "feat: add customer sync path")

    write("backend/app/crm.py", """
        def fetch_customer():
            return "buyer"
    """)
    replace("backend/app/service.py", "from app.repository", "from app.crm import fetch_customer\nfrom app.repository")
    replace("backend/app/service.py", 'save_customer("demo")', "save_customer(fetch_customer())")
    commit("connector", "feat: connect the CRM source")

    (root / "backend/app/services").mkdir()
    git("mv", "backend/app/service.py", "backend/app/services/sync.py")
    replace("backend/app/routes.py", "app.service import", "app.services.sync import")
    replace("docs/customer-sync.md", "../backend/app/service.py", "../backend/app/services/sync.py")
    commit("move", "refactor: move sync service")

    replace("backend/app/routes.py", 'post("/sync")', 'post("/import")')
    commit("route_change", "refactor: change the backend route")

    replace("frontend/src/api.ts", "/customers/sync", "/customers/import")
    commit("rebind", "fix: update the frontend contract")

    replace("backend/app/services/sync.py", "from app.crm import fetch_customer\n", "")
    replace("backend/app/services/sync.py", "save_customer(fetch_customer())", 'save_customer("demo")')
    (root / "backend/app/crm.py").unlink()
    commit("delete", "refactor: remove the old connector")

    replace("frontend/src/api.ts", "  return fetch", "\n  // Same request after formatting.\n  return fetch")
    commit("format", "style: add spacing in the client")

    git("checkout", "-q", "-b", "status-route")
    routes = (root / "backend/app/routes.py").read_text(encoding="utf-8")
    write("backend/app/routes.py", routes + '\n@router.get("/status")\ndef status():\n    return {"ok": True}\n')
    commit("branch", "feat: add customer sync status")
    git("checkout", "-q", "main")
    write("README.md", "# Customer sync fixture\n\nSee the [sync guide](docs/customer-sync.md).\n")
    commit("main", "docs: describe the fixture")
    git("-c", "commit.gpgsign=false", "merge", "--quiet", "--no-ff", "status-route", "-m", "merge: land status route")
    revisions["merge"] = git("rev-parse", "HEAD")
    return revisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the controlled Git architecture fixture.")
    parser.add_argument("directory", type=Path, help="new directory for the generated history")
    options = parser.parse_args()
    print(json.dumps(build(options.directory), indent=2))
