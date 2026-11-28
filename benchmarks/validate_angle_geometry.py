"""Verify landmark-angle math against analytically constructed geometries."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from biomechanics.angle_calculator import (
    compute_pose_joint_angles,
    compute_pose_shoulder_abduction,
)
from biomechanics.models import Landmark, PoseFrame


_TRIPLETS = {
    "left_elbow": (11, 13, 15),
    "left_hip": (11, 23, 25),
    "left_knee": (23, 25, 27),
}


def _frame_with_triplet(
    triplet: tuple[int, int, int],
    *,
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    point_c: tuple[float, float],
) -> PoseFrame:
    landmarks = [Landmark(0.5, 0.5) for _ in range(33)]
    for index, (x, y) in zip(triplet, (point_a, point_b, point_c)):
        landmarks[index] = Landmark(x, y)
    return PoseFrame(
        timestamp_ms=0,
        frame_id=0,
        landmarks=landmarks,
        image_width=720,
        image_height=720,
    )


def validate_angle_geometry() -> dict[str, Any]:
    measurements: list[dict[str, float | str]] = []
    expected_angles = (45.0, 90.0, 180.0)
    for joint, triplet in _TRIPLETS.items():
        for expected in expected_angles:
            included = math.radians(180.0 - expected)
            frame = _frame_with_triplet(
                triplet,
                point_a=(0.8, 0.5),
                point_b=(0.5, 0.5),
                point_c=(0.5 + 0.3 * math.cos(included), 0.5 + 0.3 * math.sin(included)),
            )
            measured = compute_pose_joint_angles(frame, coordinate_space="image")[joint]
            measurements.append(
                {
                    "joint": joint,
                    "expected_deg": expected,
                    "measured_deg": measured,
                    "absolute_error_deg": abs(measured - expected),
                }
            )

    for expected in (0.0, 45.0, 90.0, 180.0):
        radius = 0.3
        angle = math.radians(expected)
        elbow = (0.5 + radius * math.sin(angle), 0.5 + radius * math.cos(angle))
        frame = _frame_with_triplet(
            (23, 11, 13),
            point_a=(0.5, 0.5 + radius),
            point_b=(0.5, 0.5),
            point_c=elbow,
        )
        flexion = compute_pose_joint_angles(frame, coordinate_space="image")[
            "left_shoulder"
        ]
        abduction = compute_pose_shoulder_abduction(frame)["left_shoulder"]
        for joint, measured in (
            ("left_shoulder_flexion_sagittal", flexion),
            ("left_shoulder_abduction_frontal", abduction),
        ):
            measurements.append(
                {
                    "joint": joint,
                    "expected_deg": expected,
                    "measured_deg": measured,
                    "absolute_error_deg": abs(measured - expected),
                }
            )

    grouped: dict[str, dict[str, int | float]] = {}
    for measurement in measurements:
        joint = str(measurement["joint"])
        errors = [
            float(item["absolute_error_deg"])
            for item in measurements
            if item["joint"] == joint
        ]
        grouped[joint] = {
            "sample_count": len(errors),
            "mae_deg": statistics.fmean(errors),
            "rmse_deg": math.sqrt(statistics.fmean(error * error for error in errors)),
            "maximum_absolute_error_deg": max(errors),
        }
    return {
        "status": "mathematical_geometry_validation",
        "reference_basis": "Analytically constructed 2D landmark triplets, not clinical or human-reference measurements.",
        "measurements": measurements,
        "metrics_by_joint": grouped,
    }


def main() -> None:
    report = validate_angle_geometry()
    json_path = Path("data/joint_angle_validation.json")
    markdown_path = Path("data/joint_angle_validation.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Mathematical Joint-Angle Validation",
        "",
        f"- Reference basis: {report['reference_basis']}",
        "- This checks the geometry formulas only; it is not clinical angle accuracy.",
        "",
        "| Joint / view | Samples | MAE (deg) | RMSE (deg) | Max abs error (deg) |",
        "|---|---:|---:|---:|---:|",
    ]
    for joint, metrics in report["metrics_by_joint"].items():
        lines.append(
            f"| {joint} | {metrics['sample_count']} | {metrics['mae_deg']:.12g} | "
            f"{metrics['rmse_deg']:.12g} | {metrics['maximum_absolute_error_deg']:.12g} |"
        )
    lines.extend(
        [
            "",
            "Shoulder flexion uses a sagittal-plane interpretation; shoulder abduction uses the same trunk-relative geometric elevation only when the camera is frontal. Neither is clinically validated by this synthetic geometry test.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"JSON report     : {json_path}")
    print(f"Markdown report : {markdown_path}")


if __name__ == "__main__":
    main()
