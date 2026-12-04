from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .bench import route, schedule_shift
from .measurement import LABELS, features
from .support import MaterialSupport

FOREST_PARAMS = dict(n_estimators=96, min_samples_leaf=3, max_features="sqrt",
                     random_state=553, class_weight="balanced", n_jobs=1)
# 回放挑门槛的搜索网格，与接口允许的票率区间一致。
THRESHOLD_GRID = [round(0.34 + 0.01 * step, 2) for step in range(62)]
MIN_LOTS = 8
WARMUP_LOTS = 3


def _fit_forest(training):
    encoder = DictVectorizer()
    vectors = encoder.fit_transform([features(row) for row in training])
    forest = ExtraTreesClassifier(**FOREST_PARAMS).fit(
        vectors, [row["disposition"] for row in training])
    return encoder, forest


def _predict_proba(encoder, forest, rows):
    vectors = encoder.transform([features(row) for row in rows])
    outputs = []
    for probabilities in forest.predict_proba(vectors):
        winner = int(np.argmax(probabilities))
        outputs.append((str(forest.classes_[winner]), float(probabilities[winner])))
    return outputs


def _has_all_labels(rows):
    frequency = Counter(row["disposition"] for row in rows)
    return all(frequency[label] > 0 for label in LABELS)


class DispositionForest:
    """按来源班次整组回放的多类分类器。

    班次按班次号排序后整组切分：最后 N//4 个班次（不少于 2 个）整体留作验收，
    既不参与拟合也不参与挑门槛；其余为开发班次，用扩展窗口逐班回放——
    每次只用更早的班次拟合、预测下一个班次——汇总回放票率挑再研票率门槛。
    """

    def __init__(self, history, bench_minutes):
        lots = sorted({row["shift_lot"] for row in history})
        if len(lots) < MIN_LOTS:
            raise ValueError(f"至少需要{MIN_LOTS}个独立的历史班次")
        acceptance_count = max(2, len(lots) // 4)
        self.acceptance_lots = lots[-acceptance_count:]
        dev_lots = lots[:-acceptance_count]
        if len(dev_lots) <= WARMUP_LOTS:
            raise ValueError("开发班次不足，无法逐班回放挑门槛")
        acceptance_set = set(self.acceptance_lots)
        self.training = [row for row in history if row["shift_lot"] not in acceptance_set]
        self.acceptance_rows = [row for row in history if row["shift_lot"] in acceptance_set]
        if not _has_all_labels(self.training):
            raise ValueError("开发班次须覆盖三类足量确认刀尖")
        if any(not _has_all_labels(group) for group in (
                [row for row in self.acceptance_rows if row["shift_lot"] == lot]
                for lot in self.acceptance_lots)):
            raise ValueError("每个验收班次须覆盖三类确认刀尖")

        self.replay = self._replay(history, dev_lots)
        self.threshold, self.threshold_report = self._pick_threshold(self.replay)
        self.encoder, self.forest = _fit_forest(self.training)
        self.support = MaterialSupport(self.training)
        self.bench_minutes = bench_minutes
        self.metrics = self._build_metrics()

    def _replay(self, history, dev_lots):
        """扩展窗口逐班回放：只用更早班次拟合，预测下一班，全程不碰验收班。"""
        by_lot = {lot: [row for row in history if row["shift_lot"] == lot] for lot in dev_lots}
        replay = []
        for index in range(WARMUP_LOTS, len(dev_lots)):
            train_lots, target_lot = dev_lots[:index], dev_lots[index]
            training = [row for lot in train_lots for row in by_lot[lot]]
            if not _has_all_labels(training):
                continue
            encoder, forest = _fit_forest(training)
            target = by_lot[target_lot]
            for row, (label, probability) in zip(target, _predict_proba(encoder, forest, target)):
                replay.append({
                    "case_id": row["case_id"], "shift_lot": target_lot,
                    "material": row["material"], "true_label": row["disposition"],
                    "prediction": label, "probability": round(probability, 5),
                })
        if not replay:
            raise ValueError("历史班次回放未产生有效预测，无法挑门槛")
        return replay

    @staticmethod
    def _pick_threshold(replay):
        """在回放票率上挑门槛：先保证零报废刀尖排进再研，再尽量多排该再研的。"""
        search = []
        for threshold in THRESHOLD_GRID:
            danger, regrind_hits, leak_hits, eligible = 0, 0, 0, 0
            for record in replay:
                if record["probability"] < threshold or record["prediction"] != "regrind":
                    continue
                eligible += 1
                if record["true_label"] == "regrind":
                    regrind_hits += 1
                elif record["true_label"] == "retire":
                    danger += 1
                else:
                    leak_hits += 1
            search.append({"threshold": threshold, "retire_in_regrind": danger,
                           "regrind_captured": regrind_hits,
                           "fixture_leaked": leak_hits, "eligible": eligible})
        safe = [candidate for candidate in search if candidate["retire_in_regrind"] == 0]
        chosen_pool = safe or search
        best_captured = max(candidate["regrind_captured"] for candidate in chosen_pool)
        # 同为零报废且再研命中最多时，取最低门槛（尽量多排），并优先夹持漏判更少的。
        chosen = sorted(
            (candidate for candidate in chosen_pool
             if candidate["regrind_captured"] == best_captured),
            key=lambda candidate: (candidate["fixture_leaked"], candidate["threshold"]),
        )[0]
        return chosen["threshold"], {
            "search": search, "selected": chosen,
            "safe_feasible": bool(safe),
            "replay_shifts": sorted({record["shift_lot"] for record in replay}),
            "replay_tips": len(replay),
        }

    def _build_metrics(self):
        predictions = dict(zip(
            (row["case_id"] for row in self.acceptance_rows),
            _predict_proba(self.encoder, self.forest, self.acceptance_rows)))
        expected = [row["disposition"] for row in self.acceptance_rows]
        predicted = [predictions[row["case_id"]][0] for row in self.acceptance_rows]
        confusion = confusion_matrix(expected, predicted, labels=self.forest.classes_).tolist()
        # 用本班分钟限额对每个验收班逐班排班，材料级兜底规则与生产排班完全一致。
        shift_results = []
        for lot in self.acceptance_lots:
            rows_in_lot = [row for row in self.acceptance_rows if row["shift_lot"] == lot]
            labels = {row["case_id"]: row["disposition"] for row in rows_in_lot}
            items = []
            for row in rows_in_lot:
                label, probability = predictions[row["case_id"]]
                items.append(route(row, label, probability,
                                   self.support.issue(row), self.threshold))
            used, report = schedule_shift(items, self.bench_minutes, true_labels=labels)
            shift_results.append({"shift_lot": lot, "budget_minutes": self.bench_minutes,
                                  "used_minutes": used, **{
                                      key: value for key, value in report.items()
                                      if key != "budget_minutes"}})
        return {
            "training_tips": len(self.training),
            "development_lots": sorted({row["shift_lot"] for row in self.training}),
            "acceptance_lots": self.acceptance_lots,
            "acceptance_tips": len(self.acceptance_rows),
            "class_order": self.forest.classes_.tolist(),
            "acceptance_balanced_accuracy": round(
                float(balanced_accuracy_score(expected, predicted)), 5),
            "acceptance_confusion": confusion,
            "regrind_threshold": self.threshold,
            "threshold_source": "历史班次回放",
            "threshold_report": self.threshold_report,
            "acceptance_shifts": shift_results,
            "acceptance_passed": all(shift["passed"] for shift in shift_results),
            "bench_budget_per_shift": self.bench_minutes,
        }

    def predict(self, rows):
        for label, probability in _predict_proba(self.encoder, self.forest, rows):
            yield label, probability
