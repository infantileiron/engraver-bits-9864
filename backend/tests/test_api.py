import csv
import io
import threading

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert

from src.business.demo import rows as demo_rows
from src.csv_input import canonicalize, FIELDS
from src.security import hash_password
from src.storage import engine, initialize
from src.accounts import accounts
from src import main as main_module
from src.runs import runs
from src.reviews import reviews

PASSWORD = "Yangfan-demo-2026"


@pytest.fixture(scope="module")
def client():
    initialize()
    with engine.begin() as conn:
        for table in (reviews, runs, accounts):
            conn.execute(table.delete())
        conn.execute(text("DELETE FROM datasets"))
        conn.execute(text("DELETE FROM events"))
        for role, email in (("analyst", "analyst@demo.local"),
                            ("reviewer", "reviewer@demo.local"),
                            ("viewer", "viewer@demo.local")):
            conn.execute(insert(accounts).values(
                email=email, role=role, password_hash=hash_password(PASSWORD))
                .on_conflict_do_nothing(index_elements=[accounts.c.email]))
    with TestClient(main_module.app) as test_client:
        yield test_client


def login(client, email):
    response = client.post("/api/auth/login", json={"email": email, "password": PASSWORD})
    assert response.status_code == 200
    return response.json()["token"]


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def to_csv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(FIELDS))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def import_corrected(client, token, rows, name):
    response = client.post("/api/datasets", content=to_csv(canonicalize(rows)),
                           headers={**auth(token), "Content-Type": "text/csv",
                                    "X-Dataset-Name": name})
    assert response.status_code in (200, 201), response.text
    return response.json()["dataset"]


def start_and_wait(client, token, dataset_id):
    response = client.post("/api/runs", json={"dataset_id": dataset_id, "options": {}},
                           headers=auth(token))
    assert response.status_code == 202, response.text
    run_id = response.json()["id"]
    # 同步执行一次 worker 处理，避免依赖常驻进程
    from src.worker import process_once
    assert process_once() is True
    detail = client.get(f"/api/runs/{run_id}", headers=auth(token)).json()
    assert detail["status"] == "succeeded", detail
    return run_id


@pytest.fixture(scope="module")
def tokens(client):
    return {role: login(client, f"{role}@demo.local") for role in ("analyst", "reviewer", "viewer")}


def test_full_flow_review_stale_after_label_correction(client, tokens):
    analyst, reviewer, viewer = tokens["analyst"], tokens["reviewer"], tokens["viewer"]
    base = demo_rows()
    first = import_corrected(client, analyst, base, "v1.csv")

    # 同批 case_id 的标签更正：把一支历史 regrind 改成 retire
    corrected = [dict(row) for row in base]
    target = next(row for row in corrected if row["cohort"] == "history"
                  and row["disposition"] == "regrind")
    target["disposition"] = "retire"
    second = import_corrected(client, analyst, corrected, "v2.csv")

    # 同批样本共享 version_key，版本号递增
    assert first["version_key"] == second["version_key"]
    assert second["version"] == first["version"] + 1

    run_id = start_and_wait(client, analyst, first["id"])

    # 旧版清单查询时被标记 stale
    plan = client.get(f"/api/plans/{run_id}", headers=auth(viewer)).json()
    assert plan["stale"] is True
    assert plan["superseded_by"]["superseded_by_dataset_id"] == second["id"]

    # 待签发清单已失效，签发被拒
    blocked = client.post(f"/api/plans/{run_id}/review",
                          json={"decision": "approved", "note": "尝试签发旧版清单"},
                          headers=auth(reviewer))
    assert blocked.status_code == 409
    assert "失效" in blocked.json()["detail"]

    # 按新版重算后可以正常签发
    new_run_id = start_and_wait(client, analyst, second["id"])
    fresh_plan = client.get(f"/api/plans/{new_run_id}", headers=auth(reviewer)).json()
    assert fresh_plan["stale"] is False
    approved = client.post(f"/api/plans/{new_run_id}/review",
                           json={"decision": "approved", "note": "按更正后新版重算并核对"},
                           headers=auth(reviewer))
    assert approved.status_code == 201, approved.text

    # 同一 run 重复签发被拒
    duplicate = client.post(f"/api/plans/{new_run_id}/review",
                            json={"decision": "returned", "note": "重复提交"},
                            headers=auth(reviewer))
    assert duplicate.status_code == 409

    # 已签发清单仍可查询、可导出
    export = client.get(f"/api/plans/{new_run_id}/export", headers=auth(viewer))
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")

    # 再来一次标签更正：已签发的 run 仍可查，只是带 stale 标记
    corrected_again = [dict(row) for row in corrected]
    corrected_again[0]["radius_um"] = round(corrected_again[0]["radius_um"] + 0.5, 2)
    third = import_corrected(client, analyst, corrected_again, "v3.csv")
    assert third["version_key"] == second["version_key"]
    old_plan = client.get(f"/api/plans/{new_run_id}", headers=auth(viewer)).json()
    assert old_plan["stale"] is True
    assert old_plan["review"]["decision"] == "approved"
    assert client.get(f"/api/plans/{new_run_id}/export", headers=auth(viewer)).status_code == 200


def test_reimport_same_csv_does_not_bump_version(client, tokens):
    token = tokens["analyst"]
    rows = canonicalize(demo_rows())
    one = import_corrected(client, token, rows, "same-a.csv")
    two = import_corrected(client, token, rows, "same-b.csv")
    # 内容哈希去重：返回同一条数据集记录，不产生新版本
    assert one["id"] == two["id"] and one["version"] == two["version"]


def test_role_enforcement(client, tokens):
    viewer = tokens["viewer"]
    response = client.post("/api/runs", json={"dataset_id": "a" * 32, "options": {}},
                           headers=auth(viewer))
    assert response.status_code == 403
    response = client.post("/api/plans/x/review",
                           json={"decision": "approved", "note": "无权签发"},
                           headers=auth(tokens["analyst"]))
    assert response.status_code == 403
    assert client.get("/api/datasets", headers=auth(tokens["viewer"])).status_code == 200


def test_review_and_correction_serialize_by_effective_order(client, tokens):
    analyst, reviewer = tokens["analyst"], tokens["reviewer"]
    # 独立 case_id 前缀 -> 独立 version_key，保证该批次当前是最新版本
    fresh_rows = [{**row, "case_id": f"RACE-{row['case_id']}"} for row in demo_rows()]
    dataset = import_corrected(client, analyst, fresh_rows, "race.csv")
    run_id = start_and_wait(client, analyst, dataset["id"])
    barrier = threading.Barrier(2)
    outcomes = {}

    def approve():
        barrier.wait()
        outcomes["review"] = client.post(
            f"/api/plans/{run_id}/review",
            json={"decision": "approved", "note": "并发签发"}, headers=auth(reviewer)).status_code

    def correct():
        barrier.wait()
        corrected = [dict(row) for row in fresh_rows]
        corrected[1]["chip_um"] = round(corrected[1]["chip_um"] + 0.3, 2)
        outcomes["correction"] = import_corrected(client, analyst, corrected, "race-v2.csv")

    thread = threading.Thread(target=correct)
    thread.start()
    approve()
    thread.join()
    assert outcomes["review"] in (201, 409)
    plan = client.get(f"/api/plans/{run_id}", headers=auth(reviewer)).json()
    if outcomes["review"] == 201:
        # 签发生效在前：当时清单有效；更正随后到达，已签发清单仍可查
        assert plan["review"]["decision"] == "approved"
        assert client.get(f"/api/plans/{run_id}/export",
                          headers=auth(reviewer)).status_code == 200
    else:
        # 更正生效在前：待签发清单已失效，签发被拒
        assert plan["stale"] is True
    # 无论谁先，更正到达后清单都应标记为 stale
    assert plan["stale"] is True


def test_export_requires_approval(client, tokens):
    analyst, reviewer = tokens["analyst"], tokens["viewer"]
    dataset = import_corrected(client, analyst, demo_rows(), "no-approval.csv")
    run_id = start_and_wait(client, analyst, dataset["id"])
    assert client.get(f"/api/plans/{run_id}/export", headers=auth(reviewer)).status_code == 409


def test_metrics_expose_acceptance_and_threshold(client, tokens):
    analyst = tokens["analyst"]
    dataset = import_corrected(client, analyst, demo_rows(), "metrics.csv")
    run_id = start_and_wait(client, analyst, dataset["id"])
    detail = client.get(f"/api/runs/{run_id}", headers=auth(analyst)).json()
    metrics = detail["result"]["metrics"]
    assert len(metrics["acceptance_lots"]) >= 2
    assert metrics["threshold_source"] == "历史班次回放"
    assert metrics["threshold_report"]["selected"]["retire_in_regrind"] == 0
    assert "candidate_shift" in metrics
    for shift in metrics["acceptance_shifts"]:
        assert shift["used_minutes"] <= shift["budget_minutes"]
