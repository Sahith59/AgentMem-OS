"""Offline consistency checks for the released aggregates, without a model or DB."""

import json
import unittest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


ENGLISH = load("english-2026-12-05.json")
NOVEMBER = ENGLISH["november_27"]
SARVAM = load("sarvam-2026-11-25.json")


class ResearchSnapshots(unittest.TestCase):
    def check_pair(self, row, before, after, n):
        self.assertEqual(sum(row.values()), n)
        self.assertEqual(row["both_right"] + row["loss"], before)
        self.assertEqual(row["both_right"] + row["gain"], after)

    def test_saved_english_runs(self):
        runs = ENGLISH["historical_full_runs"]
        hits = runs["correct"]
        self.assertEqual(runs["n"], 500)
        self.assertEqual(hits, {"w1": 413, "repeat1": 418, "repeat2": 418, "precision": 423})
        self.check_pair(runs["repeat1_to_repeat2"], 418, 418, 500)
        for name in ("w1", "repeat1", "repeat2"):
            self.check_pair(runs["vs_precision"][name], hits[name], hits["precision"], 500)
        bridge = load("terra-bridge-2026-10-04.json")
        self.assertEqual(bridge["old_correct"], hits["precision"])
        self.assertEqual(
            bridge["new_correct"],
            hits["precision"] + bridge["grade_gains"] - bridge["grade_losses"],
        )

    def test_source_screen(self):
        study = NOVEMBER["source_selection"]
        self.assertEqual(study["misses"]["cases"], 77)
        self.assertEqual(study["historical_correct"]["cases"], 423)
        for comparator in ("vs_baseline", "vs_joint"):
            for metric in ("gained_source", "lost_source"):
                total = sum(
                    study[group][comparator][metric] for group in ("misses", "historical_correct")
                )
                self.assertEqual(total, study["all"][comparator][metric])
        review = study["review"]
        self.assertLess(review["necessary_fact"], review["necessary_fact_minimum"])
        self.assertEqual(review["decision"], "STOP_BEFORE_ANSWER_RUN")

    def test_component_results(self):
        ecb = NOVEMBER["ecb_plus"]
        for seed, paired in zip((17, 31, 47), (800, 802, 802)):
            self.assertEqual(ecb["online_correct"][f"absolute{seed}"], 802)
            self.assertEqual(ecb["online_correct"][f"paired{seed}"], paired)
        calendar = NOVEMBER["calendar"]
        scores = []
        for arm in ("current", "prefix"):
            matrix = calendar[arm]
            self.assertEqual(sum(map(sum, matrix)), 13336)
            # For each class, F1 = 2 * true positives / (actual + predicted).
            scores.append(
                sum(
                    2 * row[i] / (sum(row) + sum(r[i] for r in matrix))
                    for i, row in enumerate(matrix)
                )
                / len(calendar["labels"])
            )
        self.assertEqual([round(x * 100, 2) for x in scores], [82.50, 87.23])
        self.assertEqual(round((scores[1] - scores[0]) * 100, 2), 4.72)
        panels = NOVEMBER["authored_panels"]
        self.assertEqual(sum(panel["requests"] for panel in panels), 512)

    def test_december_pilot(self):
        pilot = ENGLISH["december_05"]
        qa = pilot["qa"]
        patterns = qa["outcome_patterns"]
        self.assertEqual(sum(patterns.values()), qa["cases"])
        self.assertEqual(qa["arms_in_bit_order"], ["ordinary", "matched_lexical", "witness"])
        for i, arm in enumerate(qa["arms_in_bit_order"]):
            self.assertEqual(
                sum(n for bits, n in patterns.items() if bits[i] == "1"), qa["correct"][arm]
            )
        self.assertEqual(sum(n for bits, n in patterns.items() if bits[0] + bits[2] == "01"), 2)
        self.assertEqual(sum(n for bits, n in patterns.items() if bits[0] + bits[2] == "10"), 0)
        prices = pilot["authored_prices"]
        self.assertEqual(prices["correct"], {"raw": 24, "instruction": 24})
        self.assertEqual(
            pilot["calls"], 2 * len(qa["arms_in_bit_order"]) * qa["cases"] + 2 * prices["cases"]
        )

    def test_sarvam_repeats(self):
        self.assertEqual(SARVAM["scenarios"] * 3 * 2, SARVAM["histories"])
        self.assertEqual(SARVAM["histories"] * 2, SARVAM["reports"])
        self.assertEqual(set(SARVAM["models"]), {"sarvam-105b", "sarvam-105b-conversations"})
        for model in SARVAM["models"].values():
            total = model["all"]
            self.assertEqual(total["histories"], 120)
            for lang in ("all", "en", "hi", "te"):
                group = model[lang]
                self.check_pair(
                    group["paired_factual"],
                    group["r1"]["factual_correct"],
                    group["r2"]["factual_correct"],
                    group["histories"],
                )
            for i, run in enumerate(("r1", "r2")):
                families = model["factual_by_family"].values()
                self.assertEqual(sum(f[i] for f in families), total[run]["factual_correct"])
                for metric, value in total[run].items():
                    self.assertEqual(
                        sum(model[language][run][metric] for language in ("en", "hi", "te")), value
                    )
                full = total[run]["fully_correct_raw"]
                self.assertLessEqual(
                    full, min(total[run]["factual_correct"], total[run]["raw_status_correct"])
                )


if __name__ == "__main__":
    unittest.main()
