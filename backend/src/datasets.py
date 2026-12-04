from hashlib import sha256
from uuid import uuid4

from sqlalchemy import Column, DateTime, Integer, String, Table, Text, func, select
from sqlalchemy.dialects.postgresql import insert
import json

from src.audit import record
from src.storage import metadata

datasets = Table(
    "datasets", metadata,
    Column("id", String(32), primary_key=True),
    Column("name", String(150), nullable=False),
    # 同一批 case_id（同一套刀尖样本）的历次导入共享 version_key；
    # 标签更正后重新导入会产生同键的新版本，旧版本待签发清单据此失效。
    Column("version_key", String(64), index=True, nullable=False),
    Column("version", Integer, nullable=False),
    Column("checksum", String(64), unique=True, nullable=False),
    Column("size", Integer, nullable=False),
    Column("payload", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
)
SUMMARY = [datasets.c[key] for key in
           ("id", "name", "version_key", "version", "checksum", "size", "created_at")]


def version_key_for(rows):
    """按本批全部 case_id 生成版本键：同一批刀尖的标签更正共享同一键。"""
    case_ids = sorted(row["case_id"] for row in rows)
    return sha256("\n".join(case_ids).encode("utf-8")).hexdigest()


def save_dataset(conn, name, rows, actor):
    payload = json.dumps(sorted(rows, key=lambda row: row["case_id"]), ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    checksum = sha256(payload.encode("utf-8")).hexdigest()
    version_key = version_key_for(rows)
    previous = conn.execute(
        select(func.coalesce(func.max(datasets.c.version), 0)).where(
            datasets.c.version_key == version_key)).scalar_one()
    query = (
        insert(datasets).values(id=uuid4().hex, name=name, version_key=version_key,
                                version=previous + 1, checksum=checksum, size=len(rows),
                                payload=payload)
        .on_conflict_do_nothing(index_elements=[datasets.c.checksum]).returning(*SUMMARY)
    )
    inserted = conn.execute(query).mappings().one_or_none()
    if inserted is not None:
        record(conn, actor, "dataset_imported", inserted["id"])
        return dict(inserted), True
    existing = conn.execute(select(*SUMMARY).where(datasets.c.checksum == checksum)).mappings().one()
    return dict(existing), False


def list_datasets(conn, limit, offset):
    query = select(*SUMMARY).order_by(datasets.c.created_at.desc(), datasets.c.id).limit(limit).offset(offset)
    return [dict(row) for row in conn.execute(query).mappings()]


def read_dataset(conn, dataset_id):
    row = conn.execute(select(datasets).where(datasets.c.id == dataset_id)).mappings().one_or_none()
    if row is None:
        return None
    return [*json.loads(row["payload"])]


def read_dataset_meta(conn, dataset_id):
    row = conn.execute(
        select(datasets.c.id, datasets.c.version_key, datasets.c.version, datasets.c.created_at)
        .where(datasets.c.id == dataset_id)).mappings().one_or_none()
    return dict(row) if row is not None else None


def find_newer_version(conn, version_key, version, created_at):
    """同一版本键下是否存在更新的数据版本（标签更正后旧清单失效的依据）。"""
    row = conn.execute(
        select(datasets.c.id, datasets.c.version, datasets.c.created_at)
        .where(datasets.c.version_key == version_key)
        .where((datasets.c.version > version)
               | ((datasets.c.version == version) & (datasets.c.created_at > created_at)))
        .order_by(datasets.c.version.desc(), datasets.c.created_at.desc())
        .limit(1)).mappings().one_or_none()
    return dict(row) if row is not None else None
