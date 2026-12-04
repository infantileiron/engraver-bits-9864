from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text

from src.business.profile import PROFILE
from src.contracts import ReviewInput
from src.datasets import find_newer_version, read_dataset_meta
from src.exports import as_csv
from src.reviews import decide, read_review
from src.runs import read_run
from src.security import identity, require_role
from src.settings import JWT_ISSUER
from src.storage import engine

router = APIRouter(prefix="/api/plans")
# 与“签发/标签更正生效顺序”相关的串行锁，保证以实际生效顺序为准。
REVIEW_LOCK_KEY = 1373212002


def _load_run(conn, run_id):
    run = read_run(conn, run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    if run["status"] != "succeeded":
        raise HTTPException(409, "A successful calculation is required")
    return run


def _stale_status(conn, run):
    """同批刀尖出现更新数据版本时，旧版待签发清单即失效。"""
    meta = read_dataset_meta(conn, run["dataset_id"])
    if meta is None:
        return None
    newer = find_newer_version(conn, meta["version_key"], meta["version"], meta["created_at"])
    if newer is None:
        return None
    return {"stale": True, "version_key": meta["version_key"],
            "dataset_version": meta["version"],
            "superseded_by_dataset_id": newer["id"], "superseded_version": newer["version"]}


@router.get("/{run_id}")
def plan(run_id: str, actor=Depends(identity)):
    with engine.connect() as conn:
        run = _load_run(conn, run_id)
        review = read_review(conn, run_id)
        stale = _stale_status(conn, run)
    return {"run_id": run_id, "project": PROFILE["title"], "review": review,
            "stale": stale is not None, "superseded_by": stale,
            "items": run["result"]["items"]}


@router.post("/{run_id}/review", status_code=201)
def review_plan(run_id: str, payload: ReviewInput, actor=Depends(require_role("reviewer"))):
    with engine.begin() as conn:
        # 与并发标签更正（数据集导入）按同一把事务锁串行，以实际生效顺序为准。
        conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": REVIEW_LOCK_KEY})
        run = _load_run(conn, run_id)
        if _stale_status(conn, run) is not None:
            raise HTTPException(
                409, "历史标签已更正，旧版待签发清单失效，请按新版数据重新计算后再签发")
        review = decide(conn, run_id, actor["email"], payload.decision, payload.note)
        if review is None:
            raise HTTPException(409, "The plan already has a recorded decision; submit a new run")
    return review


@router.get("/{run_id}/export")
def export_plan(run_id: str, actor=Depends(identity)):
    with engine.connect() as conn:
        run = _load_run(conn, run_id)
        review = read_review(conn, run_id)
    if review is None or review["decision"] != "approved":
        raise HTTPException(409, "Approval is required before handoff")
    # 已签发清单即使被后续标签更正取代，仍然可查、可导出留档。
    return as_csv(run["result"]["items"], f"{JWT_ISSUER}-{run_id[:8]}.csv")
