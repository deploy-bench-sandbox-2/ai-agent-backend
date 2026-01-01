import os

APP_ID = "ai-agent-backend"
EXPECTED_MIGRATION = "002_health_probe"
EMBEDDING_DIMENSIONS = 64

DATABASE_URL = os.environ.get("DATABASE_URL", "postgres://postgres:postgres@localhost:5432/postgres")
APP_API_KEY = os.environ.get("APP_API_KEY", "")
