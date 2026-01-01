# ai-agent-backend

A small retrieval agent backend. Documents are stored in Postgres with a deterministic, hash based embedding in a pgvector column. A two-step LangGraph agent retrieves the most similar documents, then answers through a built-in stub chat model, so no model provider or model key is needed.

`POST /chat` answers with a Server-Sent Events stream: one `sources` event with the retrieved document ids, one `token` event per word of the answer, then a `done` event.

Schema migrations live in `app/migrate.py`. They include `CREATE EXTENSION IF NOT EXISTS vector` and are not applied when the web process starts.

## Endpoints

- `POST /documents` with JSON `{"text": "..."}` stores a document and its embedding.
- `POST /chat` with JSON `{"message": "..."}` returns the event stream. `?pace_ms=` sets the pause between tokens in milliseconds (default 50, maximum 2000), so a stream can last a minute or more.
- `GET /health` returns JSON with checks `database`, `migrations`, `pgvector`, `agent` and `secrets`. The status is 200 when every check passes and 503 otherwise. An optional `?nonce=` (1 to 64 characters, letters, digits, `_`, `-`) is written to and read back from the database and echoed in the response.

`/documents` and `/chat` require the header `Authorization: Bearer <APP_API_KEY>`.

## Environment variables

- `DATABASE_URL`: Postgres connection URL for a database that can load the `vector` extension. Default `postgres://postgres:postgres@localhost:5432/postgres`.
- `APP_API_KEY`: bearer token for `/documents` and `/chat`. No default; when it is empty those endpoints answer 503 and the `secrets` health check fails.
- `PORT`: HTTP port of the web process. Default 8080.
