# Scripts

Local tools for looking inside the harness, run by you or by Claude. None ships in an image
(`.dockerignore` excludes `scripts/`); production jobs live in `src/harness/cli/`.

Run them from the repo root: settings, `.env` and the default paths (`./harness.sqlite`,
`./data/...`) are relative to it. Every read command takes `--json`, and `--help` on any command
lists its options. `_common.py` holds what both scripts share, and `_stores.py` holds `db.py`'s
two readers (SQLite and Postgres); neither is run on its own.

## `db.py`: conversations and run history

Reads the API's database read-only. With `HARNESS_CHECKPOINTER=sqlite` (the default) that's the
file `HARNESS_CHECKPOINTER_URL` names, or `--db PATH`. With `HARNESS_CHECKPOINTER=postgres` it's the
Postgres `HARNESS_CHECKPOINTER_URL` names, and that URL never goes on the command line.

Never put the production URL in `.env`. `make api` and Compose's `api` service read it too, so your
local API would serve from Neon and run your branch's LangGraph migrations against production.
Set both variables for one command, in a subshell (zsh):

```bash
( export HARNESS_CHECKPOINTER=postgres; read -rs HARNESS_CHECKPOINTER_URL; export HARNESS_CHECKPOINTER_URL; uv run scripts/db.py threads )
```

`read -rs` takes the pasted URL without echoing it or putting it in your shell history. The URL
disappears when the subshell ends.

A query against Neon wakes it for a few minutes. Neon's production connection string names
the image's Debian CA file (`sslrootcert=/etc/ssl/certs/ca-certificates.crt`); on a Mac, point
`sslrootcert` at certifi's bundle instead (`uv run python -m certifi` prints its path).

| Command | Shows |
|---|---|
| `uv run scripts/db.py threads` | Conversations, newest first: agent, turns, tokens, first message (`--agent`, `--limit`) |
| `uv run scripts/db.py thread 10fa` | One conversation (any unique id prefix): messages, tool calls and results, then its runs and guard decisions (`--full`, `--no-tools`) |
| `uv run scripts/db.py thread 10fa --markdown > thread.md` | The conversation as Markdown, to share it or turn it into an eval case |
| `uv run scripts/db.py usage` | Tokens per UTC day against `HARNESS_DAILY_TOKEN_BUDGET` (`--days`) |
| `uv run scripts/db.py guard --blocked` | Input-guard decisions, newest first (`--limit`) |

Exports and `--json` output can contain visitors' messages: don't commit them.

## `rag.py`: the vector index

Milvus or pgvector: `--store`, default `HARNESS_RAG_VECTOR_STORE_BACKEND`. `--dsn` points pgvector
at another database, such as a remote server with `sslmode=require`.

| Command | Shows |
|---|---|
| `uv run scripts/rag.py docs` | Every collection and its documents, with the embedding model ingest recorded (`--collection`) |
| `uv run scripts/rag.py show papers/5045` | A document's chunks in order (any unique id prefix); `papers/5045:12` shows one chunk in full |
| `uv run scripts/rag.py search "how many encoder layers?"` | What the agent's `search_documents` gets: the same embedder, k and per-document quota (`--raw` turns the quota off; `--k`, `--collection`) |
| `uv run scripts/rag.py delete --collection papers` | Deletes a collection's chunks, or only `--document-id` ones, after asking |

- Milvus Lite allows one process: stop `make api` and any eval run first.
- Take a `search` query from a `search_documents` call in `db.py thread`: the model rewrites the
  visitor's question before searching. Each search makes one embedding call.
- Without a terminal, `delete` needs `--yes`. Claude never passes it without the owner's OK.

## `wiki.py`: the website's wiki

Publishes the local `wiki/` folder (gitignored) to the Blob container the production app reads at
startup. `config/targets/luismonbo-com.yaml` names the container; `--target` picks another file.

| Command | Does |
|---|---|
| `uv run scripts/wiki.py check` | Checks the pages the way the app reads them: kebab-case `.md` paths, UTF-8, a title, at most 8,000 characters, no broken `[[links]]`, an `index.md`, no symlinks, no hidden characters (zero-width, direction-changing, invisible tags) (`--json`) |
| `uv run scripts/wiki.py diff` | Compares with the container: new, changed, only in Blob (`--full` shows the text with hidden characters escaped, `--json`) |
| `uv run scripts/wiki.py push` | Checks, shows the plan, asks, uploads, restarts the app's active revision (or wakes the app, when it has scaled to zero) and checks that the new replica logged `wiki loaded: N pages` (`--full`, `--delete`, `--no-restart`, `--yes`) |

- Sign in with `az login`. Uploads need Storage Blob Data Contributor on the container, and the
  restart a role that can restart the Container App.
- Set `WIKI_PUSH_APP` and `WIKI_PUSH_RESOURCE_GROUP` in `.env`, or pass `--app` and
  `--resource-group`. Only this script reads them.
- Writes are conditional on the diff: a page that changed in Blob in the meantime stops the push
  (run `diff` again). Blob names that aren't page paths are listed and never touched.
- The app loads every `.md` blob, so `push` refuses (and `diff` exits 1) while the container holds
  one that isn't a page path, or a page kept only in Blob that isn't UTF-8 or hides characters.
  Remove the first by hand; `--delete` removes the second.
- `push` asks on a terminal; without one it needs `--yes`. Claude never passes `--yes` or
  `--delete` without the owner's OK.

## `eval/`: eval-dataset upkeep

- `label_assist.py`: grade a retrieval pool for one case and append the case to a dataset.
- `refresh_corpus_fingerprint.py`: fold the live index's document counts into a dataset after a
  re-ingest.

## `infra/`: used by make and compose

- `validate_litellm_config.py`: checks `litellm_config.yaml`; `make up` runs it first.
- `create-databases.sql`: creates the `litellm` database in a new Postgres volume.
