"""Run behavior checks for the known-good helper in each reuse task."""

import argparse
import json
from pathlib import Path


def check_fastapi() -> list[str]:
    from fastapi_lookup_acceptance import run

    run()
    from app import crud, utils
    from app.models import Item, ItemCreate, UserCreate
    from sqlmodel import Session, SQLModel, create_engine

    if not Path(crud.__file__).resolve().is_relative_to(Path.cwd() / "app"):
        raise ValueError("Import the pinned FastAPI snapshot.")

    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    email = "reuse-owner@example.com"
    with Session(engine) as session:
        owner = crud.create_user(session=session, user_create=UserCreate(email=email, password="reuse-test-password"))
        item = crud.create_item(session=session, item_in=ItemCreate(title="Reuse fixture"), owner_id=owner.id)
        assert session.get(Item, item.id).owner_id == owner.id
        assert item.title == "Reuse fixture"
    engine.dispose()
    assert utils.verify_password_reset_token(utils.generate_password_reset_token(email)) == email
    assert utils.verify_password_reset_token("invalid-local-test-token") is None
    return ["email_lookup", "persist_item", "verify_reset"]


def check_click() -> list[str]:
    import click
    from click.testing import CliRunner
    from click.utils import _make_default_short_help

    if not Path(click.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        raise ValueError("Import the pinned Click snapshot.")

    @click.command()
    def styled():
        click.secho("ready", fg="green")

    @click.command()
    def read():
        with click.open_file("-", mode="r") as handle:
            text = handle.read()
        assert not handle.closed
        click.echo(text, nl=False)

    runner = CliRunner()
    plain = runner.invoke(styled, color=False)
    colored = runner.invoke(styled, color=True)
    assert plain.exit_code == 0 and plain.output == "ready\n"
    assert colored.exit_code == 0 and "\x1b[32mready" in colored.output
    result = runner.invoke(read, input="one\ntwo\n")
    assert result.exit_code == 0 and result.output == "one\ntwo\n", result.exception or result.output
    description = "First sentence. Second sentence.\n\nAnother paragraph."
    assert _make_default_short_help(description, max_length=30) == "First sentence."
    assert click.Command("sample", help=description).get_short_help_str(limit=30) == "First sentence."
    return ["styled_output", "open_stdin", "summarize_help"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("fastapi", "click"))
    args = parser.parse_args()
    passed = check_fastapi() if args.family == "fastapi" else check_click()
    print(json.dumps({"passed": passed}))
