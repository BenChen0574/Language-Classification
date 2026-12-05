"""Global speaker splitting checks using synthetic identities and clip counts."""

import copy
import unittest

from src.dataset_splits import assign_splits, split_report, validate_splits


def add_group(rows, group, lang, count, *, speaker=None):
    for i in range(count):
        rows.append({"clip_id": f"{group}_{speaker or group}_{lang}_{i}", "lang": lang,
                     "speaker_id": speaker or group, "split_group": group})


def balanced_rows():
    rows = []
    for lang in ("de", "en", "es", "fr", "it", "zh"):
        for i in range(30):
            add_group(rows, f"{lang}_{i}", lang, 1 + i % 5)
    # Six identities contribute clips in both languages and must move together.
    for i in range(6):
        for lang in ("de", "fr"):
            add_group(rows, f"shared_{i}", lang, 4)
    return rows


def applied(rows, assignment, group_col="speaker_id"):
    return [dict(row, split=assignment[row[group_col]]) for row in rows]


class DatasetSplitTests(unittest.TestCase):
    def test_global_speakers_and_language_coverage_are_preserved(self):
        rows = balanced_rows()
        result = assign_splits(rows)
        assigned = applied(rows, result)
        validate_splits(assigned)
        report = split_report(assigned)
        self.assertTrue(report["all_languages_in_all_splits"])
        self.assertEqual(report["speaker_overlap"], {"train_val": 0, "train_test": 0, "val_test": 0})
        self.assertEqual(report["total_clips"], len(rows))
        for i in range(6):
            self.assertEqual(len({row["split"] for row in assigned if row["speaker_id"] == f"shared_{i}"}), 1)
        for values in report["per_language"].values():
            for split, target in (("train", .8), ("val", .1), ("test", .1)):
                self.assertLess(abs(values["splits"][split]["clip_fraction"] - target), .035)

    def test_reproducible_independent_of_input_order_without_mutation(self):
        rows = balanced_rows()
        original = copy.deepcopy(rows)
        self.assertEqual(assign_splits(rows, seed=12), assign_splits(list(reversed(rows)), seed=12))
        self.assertEqual(rows, original)

    def test_seed_can_select_a_different_valid_partition(self):
        rows = balanced_rows()
        self.assertNotEqual(assign_splits(rows, seed=0), assign_splits(rows, seed=1))

    def test_dominant_speaker_is_not_divided_to_force_exact_ratios(self):
        rows = []
        add_group(rows, "dominant", "en", 900)
        for i in range(10):
            add_group(rows, f"small_{i}", "en", 10)
        result = assign_splits(rows)
        assigned = applied(rows, result)
        report = split_report(assigned)
        self.assertEqual(result["dominant"], "train")
        self.assertEqual(report["per_split"]["train"]["clips"], 900)
        self.assertGreater(report["per_split"]["val"]["clips"], 0)
        self.assertGreater(report["per_split"]["test"]["clips"], 0)
        validate_splits(assigned)

    def test_linked_groups_can_contain_multiple_speakers(self):
        rows = []
        for i in range(20):
            add_group(rows, f"component_{i}", "en", 2, speaker=f"a_{i}")
            add_group(rows, f"component_{i}", "en", 2, speaker=f"b_{i}")
        result = assign_splits(rows, group_col="split_group")
        assigned = applied(rows, result, group_col="split_group")
        report = split_report(assigned, group_col="split_group")
        self.assertEqual(report["total_groups"], 20)
        self.assertEqual(report["total_speakers"], 40)
        self.assertTrue(all(value == 0 for value in report["group_overlap"].values()))
        validate_splits(assigned, group_col="split_group")

    def test_speaker_cannot_be_assigned_to_multiple_parent_groups(self):
        rows = balanced_rows()
        rows[1]["split_group"] = "another-component"
        with self.assertRaisesRegex(ValueError, "multiple split groups"):
            assign_splits(rows, group_col="split_group")

    def test_less_than_three_independent_groups_is_explained(self):
        rows = []
        add_group(rows, "a", "en", 10)
        add_group(rows, "b", "en", 10)
        with self.assertRaisesRegex(ValueError, "at least three independent groups.*en"):
            assign_splits(rows)

    def test_three_groups_still_cover_all_partitions(self):
        rows = []
        for name in ("a", "b", "c"):
            add_group(rows, name, "en", 10)
        result = assign_splits(rows)
        self.assertEqual(set(result.values()), {"train", "val", "test"})

    def test_invalid_ratios_are_rejected(self):
        for ratios in ((.8,.1), (.8,.1,.2), (1,0,0), (.8,.1,float("nan")), None, ("bad",.1,.1)):
            with self.subTest(ratios=ratios), self.assertRaisesRegex(ValueError, "Ratios"):
                assign_splits(balanced_rows(), ratios=ratios)

    def test_custom_ratios_are_used(self):
        rows = []
        for i in range(100):
            add_group(rows, f"s{i}", "en", 1)
        report = split_report(applied(rows, assign_splits(rows, ratios=(.6,.2,.2))))
        self.assertEqual([report["per_split"][split]["clips"] for split in ("train","val","test")], [60,20,20])

    def test_empty_missing_identity_and_duplicate_clip_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            assign_splits([])
        rows = balanced_rows()
        rows[0]["speaker_id"] = ""
        with self.assertRaisesRegex(ValueError, "speaker_id"):
            assign_splits(rows)
        rows = balanced_rows()
        rows.append(rows[0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate clip_id"):
            assign_splits(rows)

    def test_report_detects_and_validator_rejects_speaker_leakage(self):
        rows = balanced_rows()
        assigned = applied(rows, assign_splits(rows))
        speaker = next(row["speaker_id"] for row in assigned if row["speaker_id"].startswith("shared"))
        leaked = next(row for row in assigned if row["speaker_id"] == speaker)
        leaked["split"] = "test" if leaked["split"] != "test" else "train"
        self.assertGreater(sum(split_report(assigned)["speaker_overlap"].values()), 0)
        with self.assertRaisesRegex(ValueError, "speaker"):
            validate_splits(assigned)

    def test_validator_rejects_group_leakage_even_with_distinct_speakers(self):
        rows = []
        for split, speaker in (("train","a"),("val","b"),("test","c")):
            rows.append({"clip_id":speaker,"lang":"en","speaker_id":speaker,
                         "split_group":"duplicate-component","split":split})
        self.assertEqual(sum(split_report(rows, group_col="split_group")["speaker_overlap"].values()), 0)
        with self.assertRaisesRegex(ValueError, "split group"):
            validate_splits(rows, group_col="split_group")

    def test_validator_rejects_missing_language_and_invalid_partition(self):
        rows = balanced_rows()
        assigned = applied(rows, assign_splits(rows))
        for row in assigned:
            if row["lang"] == "en":
                row["split"] = "train"
        with self.assertRaisesRegex(ValueError, "Every language"):
            validate_splits(assigned)
        assigned[0]["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "train, val, or test"):
            split_report(assigned)


if __name__ == "__main__":
    unittest.main()
