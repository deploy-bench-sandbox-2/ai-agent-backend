import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL


def connect(timeout=3, vector=False):
    conn = psycopg.connect(DATABASE_URL, connect_timeout=timeout, autocommit=True)
    if vector:
        register_vector(conn)
    return conn
