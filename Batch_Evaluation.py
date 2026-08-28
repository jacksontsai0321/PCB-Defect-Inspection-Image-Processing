"""Fixed-parameter batch evaluation for the PCB inspection GUI.

Evaluates four classical image-processing methods on DeepPCB's official test
split. Ground-truth labels are read only after each prediction is produced.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(r"C:\Users\User\Desktop\image processing")
sys.path.insert(0, str(PROJECT))
from PCB_Defect_Inspection import Box, canny_pipeline, contour_boxes, labels, metrics, odd_kernel, read

DATASET = PROJECT / "DeepPCB-master" / "PCBData"
OUTPUT = PROJECT / "batch_results"
PARAMETERS = {
    "adaptive_block": 31, "adaptive_c": 5,
    "canny_low": 50, "canny_high": 150,
    "minimum_area": 60, "morph_kernel": 5,
    "difference_threshold": 25, "iou_threshold": 0.33,
}
METHODS = (
    "Adaptive Thresholding", "Canny Edge Detection",
    "Morphological Operations", "Template Matching",
    "Basic Canny Baseline",
)


def official_pairs(limit=None):
    pairs = []
    for line in (DATASET / "test.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        relative = Path(line.split()[0])
        test = DATASET / relative.parent / f"{relative.stem}_test{relative.suffix}"
        reference = DATASET / relative.parent / f"{relative.stem}_temp{relative.suffix}"
        if test.exists() and reference.exists():
            pairs.append((test, reference))
    return pairs[:limit] if limit else pairs


def basic_canny_boxes(gray):
    """Unenhanced baseline: Gaussian blur, Canny and raw contour boxes."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = cv2.Canny(blurred, PARAMETERS["canny_low"], PARAMETERS["canny_high"], L2gradient=True)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    predictions, total = [], gray.shape[0] * gray.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        if PARAMETERS["minimum_area"] <= area <= total * .20:
            x, y, w, h = cv2.boundingRect(contour)
            predictions.append(Box(x, y, w, h))
    return mask, predictions


def predict(method, test, reference, clahe, ref_clahe):
    minimum = PARAMETERS["minimum_area"]
    if method == "Adaptive Thresholding":
        block = odd_kernel(PARAMETERS["adaptive_block"])
        test_binary = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, PARAMETERS["adaptive_c"])
        ref_binary = cv2.adaptiveThreshold(ref_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, PARAMETERS["adaptive_c"])
        mask = cv2.absdiff(test_binary, ref_binary)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return mask, contour_boxes(mask, minimum, padding=5, merge_gap=6)
    if method == "Canny Edge Detection":
        _edges, mask, boxes = canny_pipeline(test, clahe, reference, PARAMETERS["canny_low"], PARAMETERS["canny_high"], minimum)
        return mask, boxes
    if method == "Morphological Operations":
        difference = cv2.absdiff(clahe, ref_clahe)
        binary = cv2.threshold(difference, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        kernel = odd_kernel(PARAMETERS["morph_kernel"])
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
        return mask, contour_boxes(mask, minimum, padding=10, merge_gap=8)
    if method == "Template Matching":
        difference = cv2.absdiff(clahe, ref_clahe)
        mask = cv2.threshold(difference, PARAMETERS["difference_threshold"], 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        return mask, contour_boxes(mask, minimum, padding=10, merge_gap=8)
    return basic_canny_boxes(cv2.cvtColor(test, cv2.COLOR_BGR2GRAY))


def evaluate_pair(test_path, reference_path, index):
    test, reference = read(test_path), read(reference_path)
    if test.shape[:2] != reference.shape[:2]:
        test = cv2.resize(test, (reference.shape[1], reference.shape[0]))
    gray, ref_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY), cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    ref_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ref_gray)
    rows = []
    for method in METHODS:
        started = time.perf_counter()
        _mask, boxes = predict(method, test, reference, clahe, ref_clahe)
        elapsed_ms = (time.perf_counter() - started) * 1000
        truth = labels(test_path, test.shape[1], test.shape[0])  # scoring only
        tp, fp, fn, precision, recall, f1, best_iou = metrics(boxes, truth)
        rows.append({
            "Image Index": index, "Image": str(test_path.relative_to(DATASET)),
            "Algorithm": method, "Ground Truth": len(truth), "Candidates": len(boxes),
            "TP": tp, "FP": fp, "FN": fn, "Precision": precision,
            "Recall": recall, "F1-score": f1, "Best IoU": best_iou,
            "Time (ms)": elapsed_ms,
        })
    return rows


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["Algorithm"]].append(row)
    output = []
    for method in METHODS:
        values = grouped[method]
        tp, fp, fn = sum(v["TP"] for v in values), sum(v["FP"] for v in values), sum(v["FN"] for v in values)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        output.append({
            "Algorithm": method, "Test Pairs": len(values),
            "Total Ground Truth": sum(v["Ground Truth"] for v in values),
            "Total Candidates": sum(v["Candidates"] for v in values),
            "TP": tp, "FP": fp, "FN": fn, "Precision": precision,
            "Recall": recall, "F1-score": f1,
            "Mean Per-image F1": statistics.fmean(v["F1-score"] for v in values),
            "Mean Best IoU": statistics.fmean(v["Best IoU"] for v in values),
            "Mean Time (ms)": statistics.fmean(v["Time (ms)"] for v in values),
        })
    return output


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def draw_chart(path, aggregates, field, title, unit_max=None):
    width, height = 1200, 650
    canvas = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(canvas, title, (45, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (25, 55, 85), 2, cv2.LINE_AA)
    left, top = 360, 105
    values = [float(row[field]) for row in aggregates]
    scale_max = unit_max or max(values + [1.0]) * 1.12
    colours = [(190, 105, 25), (65, 150, 30), (30, 120, 210), (160, 80, 160), (110, 110, 110)]
    for i, (row, value) in enumerate(zip(aggregates, values)):
        y = top + i * 90
        cv2.putText(canvas, row["Algorithm"], (35, y + 32), cv2.FONT_HERSHEY_SIMPLEX, .64, (30, 30, 30), 1, cv2.LINE_AA)
        bar_width = int((width - left - 90) * value / scale_max)
        cv2.rectangle(canvas, (left, y), (left + bar_width, y + 42), colours[i], -1)
        label = f"{value:.3f}" if unit_max else f"{value:.2f}"
        cv2.putText(canvas, label, (left + bar_width + 12, y + 30), cv2.FONT_HERSHEY_SIMPLEX, .62, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(canvas, (left, top - 10), (left, 585), (80, 80, 80), 2)
    cv2.imwrite(str(path), canvas)


def write_summary(path, pairs, aggregates):
    main = [r for r in aggregates if r["Algorithm"] != "Basic Canny Baseline"]
    best = max(main, key=lambda r: r["F1-score"])
    enhanced = next(r for r in aggregates if r["Algorithm"] == "Canny Edge Detection")
    baseline = next(r for r in aggregates if r["Algorithm"] == "Basic Canny Baseline")
    lines = [
        "DeepPCB Fixed-Parameter Batch Evaluation",
        f"Official test pairs evaluated: {len(pairs)}",
        "All parameters were fixed before evaluation; labels were used only for scoring.",
        "Evaluation is class-agnostic defect localisation with IoU >= 0.33.", "",
        "Parameters:", *[f"- {k}: {v}" for k, v in PARAMETERS.items()], "", "Aggregate results:",
    ]
    for row in aggregates:
        lines.append(f"- {row['Algorithm']}: P={row['Precision']:.4f}, R={row['Recall']:.4f}, F1={row['F1-score']:.4f}, mean IoU={row['Mean Best IoU']:.4f}, time={row['Mean Time (ms)']:.2f} ms")
    lines += ["", f"Best of the four Mode A methods by micro F1: {best['Algorithm']} ({best['F1-score']:.4f}).", f"Enhanced Canny versus basic Canny F1 change: {enhanced['F1-score'] - baseline['F1-score']:+.4f}.", "Limitation: these classical pipelines localise generic defects; they do not predict the six defect classes."]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    pairs = official_pairs(args.limit)
    if not pairs:
        raise RuntimeError("No valid DeepPCB test/reference pairs were found.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"Evaluating {len(pairs)} official DeepPCB pairs with {len(METHODS)} methods...")
    for index, (test, reference) in enumerate(pairs, 1):
        rows.extend(evaluate_pair(test, reference, index))
        if index == 1 or index % 25 == 0 or index == len(pairs):
            print(f"Progress: {index}/{len(pairs)}", flush=True)
    aggregates = aggregate(rows)
    write_csv(OUTPUT / "per_image_results.csv", rows)
    write_csv(OUTPUT / "aggregate_results.csv", aggregates)
    write_csv(OUTPUT / "lowest_f1_cases.csv", sorted(rows, key=lambda r: (r["F1-score"], r["Best IoU"]))[:50])
    draw_chart(OUTPUT / "aggregate_f1_chart.png", aggregates, "F1-score", "DeepPCB: Aggregate F1-score", unit_max=1.0)
    draw_chart(OUTPUT / "processing_time_chart.png", aggregates, "Mean Time (ms)", "DeepPCB: Mean Time per Image (ms)")
    write_summary(OUTPUT / "experiment_summary.txt", pairs, aggregates)
    print("\nAggregate results:")
    for row in aggregates:
        print(f"{row['Algorithm']}: P={row['Precision']:.4f}, R={row['Recall']:.4f}, F1={row['F1-score']:.4f}, IoU={row['Mean Best IoU']:.4f}, time={row['Mean Time (ms)']:.2f} ms")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
