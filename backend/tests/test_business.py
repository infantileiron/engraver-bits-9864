import math
from random import Random

import pytest

from src.business.bench import MANUAL_REJUDGE, route, schedule_shift
from src.business.demo import rows as demo_rows
from src.business.forestry import DispositionForest
from src.business.measurement import MEASURES, config
from src.business.model import calculate
from src.business.support import MaterialSupport

PROTOTYPES = {
    "regrind": (34, 8, 14, 7, 1),
    "fixture_retest": (22, 5, 24, 25, 1),
    "retire": (53, 37, 41, 10, 3),
}
MATERIALS = ("桦木夹板", "椴木余板", "软木纤维板")
LABELS = tuple(PROTOTYPES)


def make_history(lot_count=12, seed=77, repeats=3):
    random = Random(seed)
    rows = []
    for shift in range(lot_count):
        for material_index, material in enumerate(MATERIALS):
            for label, prototype in PROTOTYPES.items():
                for repeat in range(repeats):
                    trial = [round(max(0, v + random.gauss(0, 2.0) + (material_index - 1) * 1.4), 2)
                             for v in prototype[:4]]
                    trial.append(min(4, max(0, prototype[4] + random.choice((-1, 0, 0, 1)))))
                    rows.append({
                        "case_id": f"H-{shift:02}-{material_index}-{label}-{repeat}",
                        "cohort": "history", "shift_lot": f"LOT-{shift:02}",
                        "material": material, "disposition": label,
                        **dict(zip(MEASURES, trial)),
                    })
    return rows


def make_candidate(code, material, values, lot="DEC-DAY"):
    return {"case_id": code, "cohort": "candidate", "shift_lot": lot,
            "material": material, "disposition": None, **dict(zip(MEASURES, values))}


@pytest.fixture(scope="module")
def fitted():
    history = make_history()
    return DispositionForest(history, bench_minutes=11), history


def test_acceptance_lots_are_whole_and_excluded_from_fit_and_threshold(fitted):
    forest, history = fitted
    all_lots = sorted({row["shift_lot"] for row in history})
    # 12 个班次 -> 末 3 个整班留验收，不少于 2 个
    assert forest.acceptance_lots == all_lots[-3:]
    assert len(forest.acceptance_lots) >= 2
    train_lots = {row["shift_lot"] for row in forest.training}
    assert not (train_lots & set(forest.acceptance_lots))
    # 回放班次同样不含验收班
    replay_shifts = set(forest.threshold_report["replay_shifts"])
    assert not (replay_shifts & set(forest.acceptance_lots))
    # 回放为扩展窗口：至少覆盖开发班中前 3 个之后的所有班次
    assert replay_shifts == set(all_lots[3:-3])


def test_threshold_search_keeps_retire_out_of_regrind(fitted):
    forest, _ = fitted
    selected = forest.threshold_report["selected"]
    assert selected["retire_in_regrind"] == 0
    assert forest.threshold_report["safe_feasible"] is True
    # 选中门槛在所有零报废候选中再研命中数最大
    safe = [c for c in forest.threshold_report["search"] if c["retire_in_regrind"] == 0]
    assert selected["regrind_captured"] == max(c["regrind_captured"] for c in safe)
    # 同命中数取最低门槛（尽量多排）
    ties = [c for c in safe if c["regrind_captured"] == selected["regrind_captured"]]
    assert forest.threshold == min(c["threshold"] for c in ties)
    assert 0.34 <= forest.threshold <= 0.95


def test_acceptance_simulation_uses_per_shift_budget_and_flags_materials(fitted):
    forest, _ = fitted
    shifts = forest.metrics["acceptance_shifts"]
    assert {s["shift_lot"] for s in shifts} == set(forest.acceptance_lots)
    for shift in shifts:
        assert shift["budget_minutes"] == 11
        assert shift["used_minutes"] <= 11
        for material, report in shift["materials"].items():
            if report["eligible"] and not report["scheduled"]:
                # 有候选却没排到样本 -> 该材料转人工
                assert report["manual_rejudge"], material
                assert shift["passed"] is False
            assert not report["retire_violation"]  # 合成数据可分，不应有报废混入


def test_candidate_shift_falls_back_per_material_when_nothing_scheduled():
    history = make_history()
    candidates = [
        make_candidate("C-1", MATERIALS[0], (35, 8, 14, 7, 0)),
        make_candidate("C-2", MATERIALS[0], (34, 9, 15, 8, 1)),
        make_candidate("C-3", MATERIALS[1], (36, 9, 16, 8, 2)),
    ]
    # 0 分钟限额：没有任何再研能排进，两种材料都应整组转人工
    result = calculate(history + candidates, {"bench_minutes": 0})
    by_id = {item["case_id"]: item for item in result["items"]}
    for code in ("C-1", "C-2", "C-3"):
        assert by_id[code]["action"] == MANUAL_REJUDGE
        assert "未排到再研样本" in by_id[code]["reason"]
    assert result["metrics"]["bench_used"] == 0


def test_unknown_material_and_out_of_range_go_to_bench_standard():
    history = make_history()
    candidates = [
        make_candidate("U-1", "胶木边角板", (34, 8, 14, 7, 1)),       # 未收录材料
        make_candidate("U-2", MATERIALS[2], (200, 20, 14, 6, 1)),     # 超参考跨度
    ]
    result = calculate(history + candidates, {})
    by_id = {item["case_id"]: item for item in result["items"]}
    for code in ("U-1", "U-2"):
        assert by_id[code]["action"] == "补台架标样"
        assert by_id[code]["model_disposition"] is None


def test_retire_tip_never_scheduled_for_regrind_on_demo():
    result = calculate(demo_rows(), {})
    for item in result["items"]:
        if item["model_disposition"] == "retire":
            assert item["action"] != "本班再研"
    retire_item = next(i for i in result["items"] if i["case_id"] == "RG-P04")
    assert retire_item["action"] == "送报废复核"


def test_acceptance_violation_flips_whole_material_to_manual():
    # 构造班次报告场景：一支真报废刀尖被模型排进再研
    items = [
        {"case_id": "A", "material": "M1", "action": "本班再研",
         "planned_regrind_minutes": 5, "model_confidence": 0.9},
        {"case_id": "B", "material": "M1", "action": "顺延再研",
         "planned_regrind_minutes": 8, "model_confidence": 0.8},
        {"case_id": "C", "material": "M2", "action": "本班再研",
         "planned_regrind_minutes": 4, "model_confidence": 0.7},
    ]
    labels = {"A": "retire", "B": "regrind", "C": "regrind"}
    _, report = schedule_shift(items, 11, true_labels=labels)
    assert report["passed"] is False
    actions = {item["case_id"]: item["action"] for item in items}
    assert actions["A"] == MANUAL_REJUDGE and actions["B"] == MANUAL_REJUDGE
    assert actions["C"] == "本班再研"  # 其它材料不受牵连
    assert report["materials"]["M1"]["retire_violation"] == ["A"]


def test_allocation_greedy_uses_minutes_and_carries_overflow():
    items = [
        {"case_id": "X1", "material": "M", "action": "等待再研排班",
         "planned_regrind_minutes": 7, "model_confidence": 0.99},
        {"case_id": "X2", "material": "M", "action": "等待再研排班",
         "planned_regrind_minutes": 4, "model_confidence": 0.6},
        {"case_id": "X3", "material": "M", "action": "等待再研排班",
         "planned_regrind_minutes": 5, "model_confidence": 0.8},
    ]
    used, report = schedule_shift(items, 10)
    actions = {item["case_id"]: item["action"] for item in items}
    # 短时长优先：X2(4)+X3(5)=9 排进，X1(7) 顺延
    assert actions["X2"] == "本班再研" and actions["X3"] == "本班再研"
    assert actions["X1"] == "顺延再研"
    assert used == 9


def test_route_low_confidence_goes_manual_regardless_of_label():
    row = make_candidate("Z1", MATERIALS[0], (34, 8, 14, 7, 1))
    item = route(row, "regrind", 0.40, None, 0.58)
    assert item["action"] == MANUAL_REJUDGE and item["reason"] == "模型分线票率不足"
    item2 = route(row, "retire", 0.40, None, 0.58)
    assert item2["action"] == MANUAL_REJUDGE


def test_config_threshold_defaults_to_none_for_replay():
    assert config({})[0] is None
    assert config({"confidence_min": 0.5})[0] == 0.5
    with pytest.raises(ValueError):
        config({"confidence_min": 0.2})
    with pytest.raises(ValueError):
        config({"confidence_min": "0.5"})
    with pytest.raises(ValueError):
        config({"unknown": 1})


def test_requires_eight_lots():
    history = make_history(lot_count=7)
    with pytest.raises(ValueError, match="8个独立的历史班次"):
        DispositionForest(history, 11)


def test_demo_pipeline_end_to_end_metrics_shape():
    result = calculate(demo_rows(), {})
    metrics = result["metrics"]
    assert metrics["threshold_overridden"] is False
    assert metrics["applied_regrind_threshold"] == metrics["regrind_threshold"]
    assert len(metrics["acceptance_lots"]) >= 2
    assert metrics["acceptance_tips"] > 0
    assert isinstance(metrics["acceptance_passed"], bool)
    # 候选 7 支全部产出动作且 id 唯一
    ids = [item["case_id"] for item in result["items"]]
    assert len(ids) == len(set(ids)) == 7
    # 显式覆盖门槛时标记来源
    overridden = calculate(demo_rows(), {"confidence_min": 0.9})
    assert overridden["metrics"]["threshold_overridden"] is True
    assert overridden["metrics"]["applied_regrind_threshold"] == 0.9


def test_material_support_ranges_cover_training_only(fitted):
    forest, _ = fitted
    support = MaterialSupport(forest.training)
    # 验收/未知材料不会出现在支持表（胶木边角板从未出现在训练）
    assert "胶木边角板" not in support.ranges
    assert set(support.ranges) == set(MATERIALS)
    outlier = make_candidate("O-1", MATERIALS[2], (200, 20, 14, 6, 1))
    assert support.issue(outlier)
    normal = make_candidate("N-1", MATERIALS[0], (34, 8, 14, 7, 1))
    assert support.issue(normal) is None
