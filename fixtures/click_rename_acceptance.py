"""Check the Click conversion contract while the helper's name changes."""

import json
from pathlib import Path
from platform import python_version

import click
from click import types
from click.testing import CliRunner


def run() -> dict:
    if not Path(click.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        raise ValueError("The test must import Click from the Git snapshot.")
    old, new = hasattr(types, "convert_type"), hasattr(types, "_convert_type")
    if old == new or hasattr(click, "_convert_type"):
        raise AssertionError("The converter must have one module-level name and no package re-export.")

    @click.command()
    @click.option("--pair", type=(int, str), required=True)
    def pair(pair):
        click.echo(f"{pair[0] + 1} {pair[1]}")

    @click.command()
    def prompt():
        click.echo(click.prompt("Count", type=int) + 1)

    runner = CliRunner()
    option = runner.invoke(pair, ["--pair", "6", "seven"])
    invalid = runner.invoke(pair, ["--pair", "bad", "seven"])
    value = runner.invoke(prompt, input="6\n")
    assert option.exit_code == 0 and option.output.strip() == "7 seven", option.output
    assert invalid.exit_code == 2 and "Invalid value" in invalid.output, invalid.output
    assert value.exit_code == 0 and value.output.splitlines()[-1] == "7", value.output
    return {"renamed": new, "python": python_version(),
            "checks": ["typed tuple option", "invalid option rejected", "typed interactive prompt"]}


if __name__ == "__main__":
    print(json.dumps(run()))
