#!/usr/bin/env python3
"""Check local training files without importing torch or loading pickle weights.

Exit 0 means the requested files pass static checks. It does NOT certify dataset
permission, teacher provenance, model compatibility, or a successful CUDA run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import struct
import sys
import zipfile

SCHEMA = "postkd.file-readiness.v1"
RAF_EXPECTED = {"train": 12271, "test": 3068}
AFFECTNET_EXPECTED = {"training": 283901, "validation": 3500}
AFFECTNET_MAP = {0: 6, 1: 3, 2: 4, 3: 0, 4: 1, 5: 2, 6: 5}
AFFECTNET_EXCLUDED = {7, 8, 9, 10}
MAX_ERROR_DETAILS = 100


class Findings:
    def __init__(self):
        self.errors = []
        self.error_count = 0

    def add(self, code, message, path=None, line=None):
        self.error_count += 1
        if len(self.errors) < MAX_ERROR_DETAILS:
            item = {"code": code, "message": message}
            if path is not None:
                item["path"] = str(path)
            if line is not None:
                item["line"] = line
            self.errors.append(item)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_path(root, value):
    """Reject both Windows and POSIX traversal even on the other operating system."""
    value = str(value).strip()
    normalized = value.replace("\\", "/")
    if (not value or "\x00" in value or PureWindowsPath(value).drive
            or PureWindowsPath(value).is_absolute()
            or PurePosixPath(normalized).is_absolute()
            or ".." in PurePosixPath(normalized).parts):
        raise ValueError("absolute, empty, or parent-traversing path")
    target = (root / normalized).resolve()
    target.relative_to(root.resolve())
    return target


def _obvious_download_error(prefix):
    text = prefix.lstrip(b"\xef\xbb\xbf \r\n\t").lower()
    if text.startswith(b"version https://git-lfs.github.com/spec/"):
        return "Git LFS pointer; actual file was not downloaded"
    if text.startswith((b"<!doctype html", b"<html", b"<?xml", b"<error")):
        return "HTML/XML download error page rather than a binary asset"
    return None


def check_weight(path, findings):
    """Hash and inspect containers only; never call pickle.load or torch.load."""
    path = Path(path)
    result = {"path": str(path), "present": path.is_file(), "file_valid": False,
              "size_bytes": None, "sha256": None,
              "model_compatibility": "not_tested"}
    if not path.is_file():
        findings.add("missing_weight", "Required weight file is absent", path)
        return result
    try:
        result["size_bytes"] = path.stat().st_size
        result["sha256"] = sha256_file(path)
        with path.open("rb") as handle:
            prefix = handle.read(512)
        problem = _obvious_download_error(prefix)
        if problem:
            raise ValueError(problem)
        if result["size_bytes"] < 1024:
            raise ValueError("Weight file is empty or implausibly small (< 1024 bytes)")
        if path.suffix == ".safetensors":
            with path.open("rb") as handle:
                header_size = struct.unpack("<Q", handle.read(8))[0]
                if not 2 <= header_size <= min(16 * 1024 * 1024, result["size_bytes"] - 8):
                    raise ValueError("Invalid safetensors header length")
                header = json.loads(handle.read(header_size).decode("utf-8"))
            if not isinstance(header, dict):
                raise ValueError("Invalid safetensors header object")
            tensor_entries = [entry for key, entry in header.items() if key != "__metadata__"]
            if not tensor_entries:
                raise ValueError("Safetensors has no tensors")
            data_size = result["size_bytes"] - 8 - header_size
            intervals = []
            dtype_sizes = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
                           "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
                           "I64": 8, "U64": 8, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
            for entry in tensor_entries:
                if not isinstance(entry, dict):
                    raise ValueError("Invalid tensor descriptor")
                offsets, shape = entry.get("data_offsets"), entry.get("shape")
                dtype_size = dtype_sizes.get(entry.get("dtype"))
                if (not isinstance(offsets, list) or len(offsets) != 2
                        or any(type(v) is not int for v in offsets)
                        or not 0 <= offsets[0] <= offsets[1] <= data_size
                        or not isinstance(shape, list)
                        or any(type(v) is not int or v < 0 for v in shape)
                        or dtype_size is None):
                    raise ValueError("Invalid safetensors tensor metadata")
                if math.prod(shape) * dtype_size != offsets[1] - offsets[0]:
                    raise ValueError("Safetensors tensor byte count mismatch")
                intervals.append(tuple(offsets))
            cursor = 0
            for start, end in sorted(intervals):
                if start != cursor:
                    raise ValueError("Safetensors data has gaps or overlapping tensors")
                cursor = end
            if cursor != data_size:
                raise ValueError("Safetensors contains unreferenced or truncated bytes")
            result["container"] = "safetensors_metadata_checked"
        elif prefix.startswith(b"PK\x03\x04"):
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                if not any(name == "data.pkl" or name.endswith("/data.pkl") for name in names):
                    raise ValueError("ZIP does not contain a PyTorch data.pkl record")
                bad_member = archive.testzip()
                if bad_member:
                    raise ValueError(f"ZIP CRC failed for {bad_member}")
            result["container"] = "pytorch_zip_crc_checked_no_deserialization"
        elif (len(prefix) >= 2 and prefix[0] == 0x80 and prefix[1] in range(2, 6)
              and bytes.fromhex("6cfc9c46f9206aa85019") in prefix[:32]):
            result["container"] = "legacy_torch_magic_signature_only_unverified"
            result["warning"] = "Legacy pickle payload is not parsed; compatibility and integrity need a trusted source."
        else:
            raise ValueError("Unrecognized weight container; not a supported PyTorch or safetensors file")
        result["file_valid"] = True
    except (OSError, ValueError, UnicodeError, struct.error, zipfile.BadZipFile, RuntimeError) as exc:
        findings.add("invalid_weight", str(exc), path)
        result["error"] = str(exc)
    return result


def check_image(path, findings, verify_images=False):
    if not path.is_file():
        findings.add("missing_image", "Manifest image is absent; it will not be silently skipped", path)
        return False
    try:
        if path.stat().st_size == 0:
            raise ValueError("Empty image file")
        with path.open("rb") as handle:
            prefix = handle.read(32)
        problem = _obvious_download_error(prefix)
        if problem:
            raise ValueError(problem)
        if not (prefix.startswith(b"\xff\xd8\xff") or prefix.startswith(b"\x89PNG\r\n\x1a\n")
                or prefix.startswith((b"GIF87a", b"GIF89a", b"BM", b"II*\x00", b"MM\x00*"))
                or prefix.startswith(b"RIFF") and prefix[8:12] == b"WEBP"):
            raise ValueError("Unrecognized image signature")
        if verify_images:
            from PIL import Image
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.convert("RGB").load()
        return True
    except (OSError, ValueError, ImportError, SyntaxError) as exc:
        findings.add("invalid_image", str(exc), path)
        return False


def _check_counts(counts, expected, classes, findings):
    for split, target in expected.items():
        if counts[split] != target:
            findings.add("nonstandard_sample_count",
                         f"{split}: found {counts[split]}, expected {target}; check dataset version and completeness")
        absent = [label for label in range(7) if not classes[split][label]]
        if absent:
            findings.add("missing_classes", f"{split}: no samples for project classes {absent}")


def check_rafdb(root, findings, verify_images=False):
    data_root = root / "data" / "RAF-DB"
    image_root = data_root / "Image" / "aligned"
    labels = data_root / "EmoLabel" / "list_patition_label.txt"
    counts = Counter()
    classes = {split: Counter() for split in RAF_EXPECTED}
    present = Counter()
    seen = set()
    result = {"root": str(data_root), "label_file": str(labels), "image_root": str(image_root),
              "source_to_project_label": {str(i): i - 1 for i in range(1, 8)},
              "expected_counts": RAF_EXPECTED}
    if not labels.is_file():
        findings.add("missing_labels", "RAF-DB label list is absent", labels)
    else:
        result["label_sha256"] = sha256_file(labels)
        try:
            with labels.open(encoding="utf-8-sig") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    fields = line.split()
                    if len(fields) != 2:
                        findings.add("invalid_row", "Expected filename and label", labels, line_number)
                        continue
                    name, raw_label = fields
                    match = re.fullmatch(r"(train|test)_\d+\.jpg", name)
                    try:
                        label = int(raw_label)
                    except ValueError:
                        label = -1
                    if match is None or label not in range(1, 8):
                        findings.add("invalid_label_or_name", f"Invalid RAF record: {name} {raw_label}", labels, line_number)
                        continue
                    if name in seen:
                        findings.add("duplicate_image", "Duplicate RAF filename", labels, line_number)
                        continue
                    seen.add(name)
                    split = match.group(1)
                    counts[split] += 1
                    classes[split][label - 1] += 1
                    image_path = image_root / name.replace(".jpg", "_aligned.jpg")
                    present[split] += int(check_image(image_path, findings, verify_images))
        except (OSError, UnicodeError) as exc:
            findings.add("unreadable_labels", str(exc), labels)
    _check_counts(counts, RAF_EXPECTED, classes, findings)
    result.update(manifest_counts=dict(counts), valid_image_counts=dict(present),
                  class_counts={key: dict(value) for key, value in classes.items()})
    return result


def check_affectnet(root, findings, verify_images=False):
    data_root = root / "data" / "AffectNet"
    image_root = data_root / "extracted" / "Manually_Annotated_Images"
    counts, present = Counter(), Counter()
    csv_rows, retained_label_rows = Counter(), Counter()
    classes = {split: Counter() for split in AFFECTNET_EXPECTED}
    excluded = {split: Counter() for split in AFFECTNET_EXPECTED}
    hashes = {}
    seen = {}
    required = {"subDirectory_filePath", "face_x", "face_y", "face_width", "face_height", "expression"}
    for split in AFFECTNET_EXPECTED:
        labels = data_root / "labels" / (split + ".csv")
        if not labels.is_file():
            findings.add("missing_labels", "AffectNet label CSV is absent", labels)
            continue
        hashes[split] = sha256_file(labels)
        try:
            with labels.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                missing = required.difference(reader.fieldnames or [])
                if missing:
                    findings.add("missing_columns", f"CSV missing columns: {sorted(missing)}", labels)
                    continue
                for line_number, row in enumerate(reader, 2):
                    csv_rows[split] += 1
                    try:
                        raw_label = int(row["expression"])
                    except (ValueError, TypeError):
                        findings.add("invalid_label", "Expression must be an integer", labels, line_number)
                        continue
                    if raw_label in AFFECTNET_EXCLUDED:
                        excluded[split][raw_label] += 1
                        continue
                    if raw_label not in AFFECTNET_MAP:
                        findings.add("invalid_label", f"Unsupported expression {raw_label}", labels, line_number)
                        continue
                    retained_label_rows[split] += 1
                    try:
                        path = safe_relative_path(image_root, row["subDirectory_filePath"] or "")
                        bbox = [float(row[field]) for field in ("face_x", "face_y", "face_width", "face_height")]
                        if not all(math.isfinite(v) for v in bbox) or bbox[2] <= 0 or bbox[3] <= 0:
                            raise ValueError("Bounding box must be finite with positive width/height")
                    except (ValueError, TypeError, OSError) as exc:
                        findings.add("invalid_record", str(exc), labels, line_number)
                        continue
                    key = str(path)
                    if key in seen:
                        findings.add("duplicate_image", f"Image already appears in {seen[key]} (possible split overlap)", labels, line_number)
                        continue
                    seen[key] = split
                    counts[split] += 1
                    classes[split][AFFECTNET_MAP[raw_label]] += 1
                    present[split] += int(check_image(path, findings, verify_images))
        except (OSError, UnicodeError, csv.Error) as exc:
            findings.add("unreadable_labels", str(exc), labels)
    _check_counts(counts, AFFECTNET_EXPECTED, classes, findings)
    return {"root": str(data_root), "image_root": str(image_root), "label_sha256": hashes,
            "source_to_project_label": AFFECTNET_MAP, "expected_counts": AFFECTNET_EXPECTED,
            "count_protocol": "Project historical seven-class protocol (283901 training / 3500 validation). Differing official releases require manual review, not an automatic declaration of corrupt data.",
            "csv_total_rows": dict(csv_rows),
            "csv_rows_with_retained_labels": dict(retained_label_rows),
            "manifest_counts": dict(counts), "valid_image_counts": dict(present),
            "class_counts": {key: dict(value) for key, value in classes.items()},
            "excluded_native_label_counts": {key: dict(value) for key, value in excluded.items()},
            "excluded_images_checked": False,
            "exclusion_reason": "Native labels 7/8/9/10 are not used by this seven-class training protocol."}


def build_report(root, dataset, without_teacher=False, verify_images=False):
    root = Path(root).resolve()
    if dataset not in {"rafdb", "affectnet7"}:
        raise ValueError("dataset must be rafdb or affectnet7")
    findings = Findings()
    if verify_images:
        try:
            import PIL  # noqa: F401
        except ImportError:
            findings.add("missing_pillow", "--verify-images requires Pillow; image decoding was not checked")
            verify_images = False
    data = (check_rafdb if dataset == "rafdb" else check_affectnet)(root, findings, verify_images)
    weights = [root / "assets" / "starnet_s1.in1k" / "model.safetensors"]
    teacher_source = {"required": not without_teacher}
    if not without_teacher:
        poster_root = root / "third_party" / "POSTER_V2"
        source = poster_root / "models" / "PosterV2_7cls.py"
        source_valid = source.is_file() and source.stat().st_size > 0
        teacher_source.update(path=str(source), present=source_valid)
        if not source_valid:
            findings.add("missing_teacher_source", "Required POSTER source file is absent or empty", source)
        weights.extend([poster_root / "models" / "ir50.pth",
                        poster_root / "models" / "pretrain" / "mobilefacenet_model_best.pth.tar",
                        poster_root / "checkpoint" / ("raf-db-model_best.pth" if dataset == "rafdb" else "affectnet-7-model_best.pth")])
    weight_results = [check_weight(path, findings) for path in weights]
    return {"schema": SCHEMA, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "root": str(root), "dataset": dataset, "mode": "ce" if without_teacher else "kd",
            "status": "files_ready" if findings.error_count == 0 else "blocked",
            "files_ready": findings.error_count == 0,
            "data": data, "weights": weight_results, "teacher_source": teacher_source,
            "image_validation": "Pillow verify and RGB decode" if verify_images else "file existence, nonempty, and basic signature only",
            "model_compatibility": "not_tested", "cuda_training": "not_tested",
            "access_state": "not_verified_by_this_tool",
            "provenance": {"dataset_authorization": "not_verified", "teacher_training_data": "not_verified",
                           "hashes": "computed locally; not matched to an independent trusted digest"},
            "warnings": ["File readiness does not certify authorization, teacher provenance, model compatibility, or GPU training.",
                         "No pickle deserialization, torch import, data download, or training was performed.",
                         "Keep official test/validation evaluation separate from checkpoint selection; checking files does not enforce that protocol."],
            "error_count": findings.error_count, "errors": findings.errors,
            "error_details_truncated": findings.error_count > len(findings.errors)}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset", required=True, choices=("rafdb", "affectnet7"))
    parser.add_argument("--without-teacher", action="store_true", help="Check CE baseline assets only")
    parser.add_argument("--verify-images", action="store_true", help="Decode every included image; requires Pillow")
    parser.add_argument("--output", type=Path, help="Save complete JSON report")
    args = parser.parse_args(argv)
    report = build_report(args.root, args.dataset, args.without_teacher, args.verify_images)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)
    return 0 if report["files_ready"] else 2


if __name__ == "__main__":
    sys.exit(main())
