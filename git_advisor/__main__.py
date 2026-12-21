"""Legacy entry point; CLI implementation lives in git_advisor.cli."""

from git_advisor.cli.common import save_embedding_result, save_space
from git_advisor.cli.main import arguments, main, query_index

__all__ = ["arguments", "main", "query_index", "save_embedding_result", "save_space"]

if __name__ == "__main__":
    raise SystemExit(main())
