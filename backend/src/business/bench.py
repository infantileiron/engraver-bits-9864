from collections import defaultdict
from math import ceil


ROUTING = {"fixture_retest": "重夹持复测", "retire": "送报废复核"}
REGRIND_PENDING = "等待再研排班"
MANUAL_REJUDGE = "刀具班人工复判"
# 这三个动作都属于模型自动分线产物，材料级兜底可以接管；补台架标样不在接管范围。
AUTO_REGRIND_ACTIONS = {REGRIND_PENDING, "顺延再研", "本班再研"}


def regrind_minutes(row):
    return 3 + ceil(row["chip_um"] / 6) + int(row["cycles"])


def route(row, prediction, probability, reason, threshold):
    minutes = regrind_minutes(row)
    item = {
        "case_id": row["case_id"], "material": row["material"], "shift_lot": row["shift_lot"],
        "model_disposition": None if reason else prediction,
        "model_confidence": None if reason else round(probability, 5),
        "planned_regrind_minutes": None, "reason": reason,
    }
    if reason:
        item["action"] = "补台架标样"
    elif probability < threshold:
        item.update(action=MANUAL_REJUDGE, reason="模型分线票率不足")
    elif prediction == "regrind":
        item.update(action=REGRIND_PENDING, planned_regrind_minutes=minutes)
    else:
        item["action"] = ROUTING[prediction]
    return item


def schedule_shift(items, budget, true_labels=None):
    """在单个班次内按分钟限额排再研，并执行按材料的人工复判兜底。

    - 再研候选按时长优先、票率次之贪心入排，排不进的顺延；
    - 某材料有再研候选却一支都没排进本班，该材料全部自动分线刀尖转人工复判；
    - 验收场景（提供 true_labels）下，若报废刀尖被排进再研，该材料整组转人工复判。
    补台架标样（材料未收录/超参考跨度）保持原动作，不参与材料级接管。
    返回 (已用分钟, 班次报告)。
    """
    eligible = [item for item in items if item["action"] == REGRIND_PENDING]
    ordered = sorted(eligible, key=lambda item: (item["planned_regrind_minutes"],
                                                 -item["model_confidence"], item["case_id"]))
    eligible_ids = {item["case_id"] for item in eligible}
    remaining = budget
    for item in ordered:
        duration = item["planned_regrind_minutes"]
        if duration <= remaining:
            before = budget - remaining
            item.update(action="本班再研", bench_start_minute=before,
                        bench_end_minute=before + duration)
            remaining -= duration
        else:
            item.update(action="顺延再研", reason="本班剩余分钟不足")

    materials = defaultdict(lambda: {"eligible": [], "scheduled": [],
                                     "retire_violation": [], "manual_rejudge": []})
    for item in items:
        report = materials[item["material"]]
        if item["case_id"] in eligible_ids:
            report["eligible"].append(item["case_id"])
        if item["action"] == "本班再研":
            report["scheduled"].append(item["case_id"])
    if true_labels is not None:
        for item in items:
            if item["action"] == "本班再研" and true_labels.get(item["case_id"]) == "retire":
                materials[item["material"]]["retire_violation"].append(item["case_id"])

    flagged = {}
    for material, report in materials.items():
        if report["retire_violation"]:
            flagged[material] = "报废刀尖进入再研排班，该材料整组转人工复判"
        elif report["eligible"] and not report["scheduled"]:
            flagged[material] = "本班该材料未排到再研样本，转人工复判"
    for material, reason in flagged.items():
        for item in items:
            if item["material"] == material and item["action"] in AUTO_REGRIND_ACTIONS:
                item.update(action=MANUAL_REJUDGE, reason=reason,
                            bench_start_minute=None, bench_end_minute=None)
                materials[material]["manual_rejudge"].append(item["case_id"])

    used = sum(item["planned_regrind_minutes"] for item in items
               if item["action"] == "本班再研")
    shift_report = {
        "budget_minutes": budget, "used_minutes": used, "remaining_minutes": budget - used,
        "materials": {material: {key: sorted(values) for key, values in report.items()}
                      for material, report in sorted(materials.items())},
        "passed": not flagged,
    }
    return used, shift_report
