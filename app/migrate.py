from app.config import EMBEDDING_DIMENSIONS
from app.db import connect

MIGRATIONS = [
    (
        "001_extension_and_documents",
        [
            "CREATE EXTENSION IF NOT EXISTS vector",
            f"""
            CREATE TABLE documents (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """,
        ],
    ),
    (
        "002_health_probe",
        [
            """
            CREATE TABLE health_probe (
                nonce TEXT PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """,
        ],
    ),
]


def run():
    with connect(timeout=10) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
        for version, statements in MIGRATIONS:
            if version in applied:
                continue
            with conn.transaction():
                for statement in statements:
                    conn.execute(statement)
                conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
            print(f"applied {version}")
        print("migrations up to date")


if __name__ == "__main__":
    run()
