from .bench import route, schedule_shift
from .forestry import DispositionForest
from .measurement import config, validate
from .support import MaterialSupport


def calculate(rows, options):
    confidence, bench_minutes = config(options)
    validate(rows)
    history = sorted((row for row in rows if row["cohort"] == "history"), key=lambda row: row["case_id"])
    candidates = sorted((row for row in rows if row["cohort"] == "candidate"), key=lambda row: row["case_id"])
    if not candidates:
        raise ValueError("本班至少需要一支待分线刀尖")
    # 验收班整组留出，拟合与门槛回放均不接触；门槛由历史班次回放自动挑出。
    forest = DispositionForest(history, bench_minutes)
    threshold = confidence if confidence is not None else forest.threshold
    support = MaterialSupport(forest.training)
    items = [route(row, label, probability, support.issue(row), threshold)
             for row, (label, probability) in zip(candidates, forest.predict(candidates))]
    candidate_lot = candidates[0]["shift_lot"]
    used_minutes, shift_report = schedule_shift(items, bench_minutes)
    metrics = {**forest.metrics, "applied_regrind_threshold": round(threshold, 5),
               "threshold_overridden": confidence is not None,
               "bench_budget": bench_minutes, "bench_used": used_minutes,
               "bench_remaining": bench_minutes - used_minutes,
               "planned_regrind": sum(item["action"] == "本班再研" for item in items),
               "candidate_shift_lot": candidate_lot,
               "candidate_shift": {key: value for key, value in shift_report.items()
                                   if key != "budget_minutes"}}
    return {"metrics": metrics, "items": items}
