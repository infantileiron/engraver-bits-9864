from hashlib import sha256
import json

from sqlalchemy import MetaData, create_engine, text

from src.settings import DATABASE_URL

metadata = MetaData()
engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args={"connect_timeout": 5})

# 旧库 datasets 表缺少版本列时的幂等补齐；同批 case_id 的存量数据按内容回填版本键。
MIGRATIONS = (
    "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS version_key VARCHAR(64)",
    "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1",
)


def _backfill_version_keys(conn):
    rows = conn.execute(text(
        "SELECT id, payload FROM datasets WHERE version_key IS NULL OR version_key = ''"
    )).mappings().all()
    for row in rows:
        case_ids = sorted(item["case_id"] for item in json.loads(row["payload"]))
        key = sha256("\n".join(case_ids).encode("utf-8")).hexdigest()
        conn.execute(text("UPDATE datasets SET version_key = :key WHERE id = :id"),
                     {"key": key, "id": row["id"]})
    conn.execute(text(
        "UPDATE datasets SET version_key = '' WHERE version_key IS NULL"))
    conn.execute(text(
        "ALTER TABLE datasets ALTER COLUMN version_key SET NOT NULL"))
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_datasets_version_key ON datasets (version_key)"))


def initialize():
    # The transaction lock makes schema creation safe during concurrent API restarts.
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(1373212001)"))
        metadata.create_all(conn)
        for statement in MIGRATIONS:
            conn.execute(text(statement))
        _backfill_version_keys(conn)


def ping():
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
