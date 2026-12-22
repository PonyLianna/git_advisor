# Publishing to PyPI

The pipeline is defined in [`.github/workflows/publish.yml`](../../.github/workflows/publish.yml) and uses **PyPI Trusted Publishing** (OIDC): no API tokens or repository secrets are required.

## What the workflow does

| Event | Action |
|---|---|
| `pull_request` to `main` | runs tests, builds `sdist` + `wheel`, runs `twine check`, and smoke-tests the wheel |
| `push` of a `v*` tag | everything in `build`, then publishes to **PyPI** via the `pypi` environment |
| `workflow_dispatch` → `testpypi` | builds and publishes to **TestPyPI** via the `testpypi` environment |
| `workflow_dispatch` → `pypi` | manual publish to **PyPI** |
| `workflow_dispatch` → `build-only` | tests, build, and artifact validation only |

Before publishing, the workflow verifies that the tag matches `project.version` from `pyproject.toml` (for example `v1.1` and `v1.1.0` are accepted for version `1.1.0`).

## One-time PyPI setup

1. In GitHub: **Settings → Environments**, create the `testpypi` and `pypi` environments.
   - For `pypi`, restrict deployment tags to `v*` (and optionally add required reviewers).
2. In PyPI: **Your account → Publishing → Add a pending publisher**:
   - PyPI Project Name: `git-advisor`
   - Owner: `PonyLianna`
   - Repository name: `git_advisor`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
3. Repeat the same on TestPyPI:
   - PyPI Project Name: `git-advisor`
   - Owner: `PonyLianna`
   - Repository name: `git_advisor`
   - Workflow name: `publish.yml`
   - Environment name: `testpypi`

## How to cut a release

1. Update `project.version` in `pyproject.toml` (and README/documentation if needed).
2. Run local checks:

   ```bash
   uv build
   uv run --with twine twine check dist/*
   python -m unittest discover -s tests
   ```

3. Commit the changes and create a tag:

   ```bash
   git tag -a v1.1.0 -m "git_advisor v1.1.0"
   git push origin main v1.1.0
   ```

4. After publication, install the package from PyPI and verify the CLI:

   ```bash
   pip install git-advisor
   git-advisor --help
   ```

For a dry run, first use **Actions → Publish to PyPI → Run workflow → target: testpypi** and install from TestPyPI:

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple git-advisor
```

## Local artifact validation

```bash
uv build
uv run --with twine twine check dist/*
python -m venv /tmp/git-advisor-wheel
/tmp/git-advisor-wheel/bin/pip install dist/*.whl
/tmp/git-advisor-wheel/bin/git-advisor --help
```

The wheel must contain `git_advisor/extractors/typescript_graph.cjs` and `git_advisor/viewer/web/index.html`.
