# Step 1 · Pilot fixture and upstream cases

Create the controlled Git repository with `python -m fixtures.pilot_repo .pilot/fixture`. The generator prints the commit SHA for each named event. The main timeline contains nine snapshots. The `branch` commit also exists in Git and enters the main timeline through `merge`.

| Event | Expected architecture |
| --- | --- |
| `initial` | `CustomerScreen` calls `sendCustomerSync`. The POST request binds to `/api/v1/customers/sync`, whose handler calls `sync_customer` and `save_customer`. `Customer` maps to the `customers` table. |
| `connector` | `fetch_customer` appears in `crm.py` and `sync_customer` calls it. |
| `move` | `sync_customer` moves into `services/sync.py`, retains its ID, and remains reachable from the route. Git records a rename. |
| `route_change` | The backend exposes `/api/v1/customers/import`. The unedited frontend request for `/sync` becomes unresolved. |
| `rebind` | The frontend requests `/import` and resolves to the mounted route. |
| `delete` | Deleting `crm.py` removes `fetch_customer` and its incoming call from the graph. |
| `format` | A comment and blank line produce a zero structural delta and zero vector delta. |
| `main` | A README edit produces a zero structural delta. |
| `merge` | `GET /api/v1/customers/status` appears in the main timeline. The commit records two parents and the graph transition uses the first parent. |

## Public repository

The [Full Stack FastAPI Template](https://github.com/fastapi/full-stack-fastapi-template) exercises React, a generated TypeScript client, FastAPI, and SQLModel. The verified run covers 104 first-parent commits. The pinned signup snapshot contains 83 parsed source files across `backend/app` and `frontend/src`. Its 21 recognized client requests each bind to a mounted endpoint under the current adapter rules. The commit subjects provide 7 feature labels, 11 refactor labels, and 3 fix labels in this window. These are coarse labels for sampling candidates.

| Before | After | Verified result |
| --- | --- | --- |
| `7a9920a` | [`c147a95`](https://github.com/fastapi/full-stack-fastapi-template/commit/c147a95563ab36eefe2bd587df55d462ef4ad4d5) | The new signup component links through the SDK to the existing endpoint and `user` table. The graph gains 3 nodes and 14 edges. |
| `db7d06b` | [`dda7934`](https://github.com/fastapi/full-stack-fastapi-template/commit/dda7934ed8bbf0c3d507fb0335d31e53394b955f) | `getItemsQueryOptions` becomes the source of the call to `ItemsService.readItems`. The graph gains 5 edges and removes 2. |
| `98bd7e6` | [`ccd85b0`](https://github.com/fastapi/full-stack-fastapi-template/commit/ccd85b098ba60de445a7b0062e9af5ffafd16ec7) | Import reordering produces a zero structural and vector delta. |

Use the [quickstart](../../README.md#run-the-public-pilot) to build the upstream index. The fixture checks run with `python -m unittest discover -s tests -v`.
