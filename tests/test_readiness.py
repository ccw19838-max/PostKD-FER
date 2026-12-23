"""File-only readiness tests. Synthetic fixtures are never training data."""
import csv
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("check_readiness", Path(__file__).resolve().parents[1] / "tools" / "check_readiness.py")
readiness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(readiness)


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, content):
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def student(self):
        header = json.dumps({"fixture": {"dtype": "U8", "shape": [1024], "data_offsets": [0, 1024]}}).encode()
        return self.write("assets/starnet_s1.in1k/model.safetensors", struct.pack("<Q", len(header)) + header + bytes(1024))

    def raf(self, missing=False, invalid_label=False):
        rows = []
        for split in ("train", "test"):
            for label in range(1, 8):
                name = f"{split}_{label:05d}.jpg"
                rows.append(f"{name} {9 if invalid_label and split == 'train' and label == 1 else label}\n")
                if not (missing and split == "train" and label == 1):
                    self.write(f"data/RAF-DB/Image/aligned/{name[:-4]}_aligned.jpg", b"\xff\xd8\xfffixture")
        self.write("data/RAF-DB/EmoLabel/list_patition_label.txt", "".join(rows).encode())

    def affectnet(self, missing=False, bad_label=False, bad_bbox=False, traversal=False):
        fields = ["subDirectory_filePath", "face_x", "face_y", "face_width", "face_height", "expression"]
        for split in ("training", "validation"):
            target = self.root / "data" / "AffectNet" / "labels" / (split + ".csv")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fields)
                writer.writeheader()
                for label in range(7):
                    name = f"{split}/{label}.jpg"
                    if not (missing and split == "training" and label == 0):
                        self.write(f"data/AffectNet/extracted/Manually_Annotated_Images/{name}", b"\xff\xd8\xfffixture")
                    writer.writerow(dict(zip(fields, ["../escape.jpg" if traversal and label == 0 else name,
                                                       0, 0, "nan" if bad_bbox and label == 0 else 20, 20,
                                                       99 if bad_label and label == 0 else label])))
                writer.writerow(dict(zip(fields, ["excluded.jpg", 0, 0, 20, 20, 7])))

    def test_missing_assets_fail_closed(self):
        report = readiness.build_report(self.root, "rafdb")
        self.assertFalse(report["files_ready"])
        self.assertTrue(any(e["code"] == "missing_weight" for e in report["errors"]))
        self.assertEqual(report["cuda_training"], "not_tested")
        self.assertEqual(report["access_state"], "not_verified_by_this_tool")

    def test_real_count_requirement_rejects_balanced_tiny_fixture(self):
        self.raf()
        self.student()
        report = readiness.build_report(self.root, "rafdb", without_teacher=True)
        self.assertFalse(report["files_ready"])
        self.assertTrue(any(e["code"] == "nonstandard_sample_count" for e in report["errors"]))

    def test_missing_image_is_not_silently_dropped(self):
        self.raf(missing=True)
        self.student()
        with patch.object(readiness, "RAF_EXPECTED", {"train": 7, "test": 7}):
            report = readiness.build_report(self.root, "rafdb", without_teacher=True)
        self.assertFalse(report["files_ready"])
        self.assertEqual(report["data"]["manifest_counts"]["train"], 7)
        self.assertEqual(report["data"]["valid_image_counts"]["train"], 6)
        self.assertTrue(any(e["code"] == "missing_image" for e in report["errors"]))

    def test_invalid_raf_label_fails(self):
        self.raf(invalid_label=True)
        self.student()
        report = readiness.build_report(self.root, "rafdb", without_teacher=True)
        self.assertTrue(any(e["code"] == "invalid_label_or_name" for e in report["errors"]))

    def test_static_ce_success_does_not_claim_model_or_cuda_validation(self):
        self.raf()
        self.student()
        with patch.object(readiness, "RAF_EXPECTED", {"train": 7, "test": 7}):
            report = readiness.build_report(self.root, "rafdb", without_teacher=True)
        self.assertTrue(report["files_ready"])
        self.assertEqual(report["model_compatibility"], "not_tested")
        self.assertEqual(report["cuda_training"], "not_tested")
        self.assertFalse(report["teacher_source"]["required"])

    def test_empty_html_lfs_and_random_weights_rejected(self):
        payloads = [b"", b"<!DOCTYPE html><html>login</html>" + b" " * 2048,
                    b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1234\n",
                    b"random-data" * 1024]
        for index, payload in enumerate(payloads):
            with self.subTest(index=index):
                target = self.write(f"weights/{index}.pth", payload)
                findings = readiness.Findings()
                self.assertFalse(readiness.check_weight(target, findings)["file_valid"])
                self.assertEqual(findings.error_count, 1)

    def test_safetensors_metadata_and_hash_are_checked(self):
        target = self.student()
        findings = readiness.Findings()
        result = readiness.check_weight(target, findings)
        self.assertTrue(result["file_valid"])
        self.assertEqual(len(result["sha256"]), 64)
        target.write_bytes(target.read_bytes()[:-1])
        self.assertFalse(readiness.check_weight(target, findings)["file_valid"])

    def test_affectnet_mapping_and_exclusion_are_explicit(self):
        self.affectnet()
        self.student()
        with patch.object(readiness, "AFFECTNET_EXPECTED", {"training": 7, "validation": 7}):
            report = readiness.build_report(self.root, "affectnet7", without_teacher=True)
        self.assertTrue(report["files_ready"])
        self.assertEqual(report["data"]["source_to_project_label"], readiness.AFFECTNET_MAP)
        self.assertEqual(report["data"]["excluded_native_label_counts"]["training"], {7: 1})

    def test_affectnet_missing_image_label_bbox_and_path_fail(self):
        for option, code in [("missing", "missing_image"), ("bad_label", "invalid_label"),
                             ("bad_bbox", "invalid_record"), ("traversal", "invalid_record")]:
            with self.subTest(option=option):
                self.affectnet(**{option: True})
                self.student()
                with patch.object(readiness, "AFFECTNET_EXPECTED", {"training": 7, "validation": 7}):
                    report = readiness.build_report(self.root, "affectnet7", without_teacher=True)
                self.assertFalse(report["files_ready"])
                self.assertTrue(any(e["code"] == code for e in report["errors"]))

    def test_cross_platform_traversal_rejected(self):
        for name in ("../x", "..\\x", "C:" + "\\x", "/x", "\\\\server\\x", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                readiness.safe_relative_path(self.root, name)


if __name__ == "__main__":
    unittest.main()
