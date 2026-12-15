#!/usr/bin/env python3
"""Generate a 2-page 1:1 true-scale A4 PDF with 4x4=16 50mm tag36h11 AprilTags (4 sides x 4 boxes)."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

A4_W_MM = 210.0
A4_H_MM = 297.0

BOX_ITEMS = {
    0: ("HOME", "station_home"),
    1: ("BOX 1", "screwdriver"),
    2: ("BOX 2", "eraser"),
    3: ("BOX 3", "glue_stick"),
    4: ("BOX 4", "small_block"),
}


def new_a4_page(title: str, subtitle: str):
    fig = plt.figure(figsize=(A4_W_MM / 25.4, A4_H_MM / 25.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, A4_W_MM)
    ax.set_ylim(0, A4_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(A4_W_MM / 2, A4_H_MM - 9, title, ha="center", va="top", fontsize=12.5, fontweight="bold")
    ax.text(
        A4_W_MM / 2,
        A4_H_MM - 15.5,
        "PRINT AT 100% / ACTUAL SIZE (DO NOT FIT TO PAGE)  |  Family: tag36h11  |  50×50 mm black square",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#222222",
    )
    ax.text(A4_W_MM / 2, A4_H_MM - 20.5, subtitle, ha="center", va="top", fontsize=7.8, color="#555555")

    rx0, ry0 = (A4_W_MM - 100.0) / 2.0, 11.0
    ax.plot([rx0, rx0 + 100.0], [ry0, ry0], color="black", lw=1.2)
    for mm in range(0, 101, 10):
        tick_h = 3.0 if mm % 50 == 0 else 1.8
        ax.plot([rx0 + mm, rx0 + mm], [ry0, ry0 + tick_h], color="black", lw=1.0)
    ax.text(
        A4_W_MM / 2,
        ry0 - 3.2,
        "VERIFY 100.0 mm WITH A RULER BEFORE CUTTING  (Keep 7.5 mm white border intact)",
        ha="center",
        va="top",
        fontsize=7.3,
        color="#333333",
    )
    return fig, ax


def draw_tag(ax, dictionary, tag_id: int, side_idx: int, cx_mm: float, cy_mm: float, size_mm: float = 50.0, quiet_mm: float = 7.5):
    mat = cv2.aruco.generateImageMarker(dictionary, tag_id, 8)
    bits = (mat > 0).astype(int)

    outer_mm = size_mm + 2.0 * quiet_mm  # 65.0 mm
    ox0 = cx_mm - outer_mm / 2.0
    oy0 = cy_mm - outer_mm / 2.0

    ax.add_patch(
        patches.Rectangle(
            (ox0, oy0),
            outer_mm,
            outer_mm,
            facecolor="white",
            edgecolor="#999999",
            linewidth=0.6,
            linestyle="--",
        )
    )

    tx0 = cx_mm - size_mm / 2.0
    ty0 = cy_mm - size_mm / 2.0
    cell = size_mm / 8.0

    ax.add_patch(patches.Rectangle((tx0, ty0), size_mm, size_mm, facecolor="black", edgecolor="none"))
    for row in range(8):
        for col in range(8):
            if bits[row, col] == 1:
                ax.add_patch(
                    patches.Rectangle(
                        (tx0 + col * cell, ty0 + (7 - row) * cell),
                        cell,
                        cell,
                        facecolor="white",
                        edgecolor="none",
                    )
                )

    box_name, item_name = BOX_ITEMS[tag_id]
    suffix = "Station" if tag_id == 0 else f"Side {side_idx}/4"
    ax.text(
        cx_mm,
        oy0 - 2.2,
        f"ID {tag_id} — {box_name} ({item_name}) | {suffix}",
        ha="center",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color="#111111",
    )


def render_and_verify(fig, dictionary, expected_ids: list[int], png_path: Path):
    fig.savefig(png_path, dpi=150)
    im = cv2.imread(str(png_path))
    det = cv2.aruco.ArucoDetector(dictionary)
    _, ids, _ = det.detectMarkers(im)
    got = sorted(int(x) for x in ids.flatten()) if ids is not None else []
    assert got == sorted(expected_ids), f"{png_path.name}: expected {sorted(expected_ids)}, got {got}"
    print(f"Verified {png_path.name}: detected {len(got)} tags -> {got}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a 2-page 1:1 A4 PDF of 50mm tag36h11 AprilTags.")
    ap.add_argument("--out", default="numbat-apriltags-boxes-4x4-50mm-a4.pdf", help="Output PDF path")
    args = ap.parse_args()
    out_pdf = Path(args.out)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

    slots_8 = [
        (39.0, 232.0),
        (105.0, 232.0),
        (171.0, 232.0),
        (39.0, 154.0),
        (105.0, 154.0),
        (171.0, 154.0),
        (72.0, 76.0),
        (138.0, 76.0),
    ]
    slots_9 = [
        (39.0, 232.0),
        (105.0, 232.0),
        (171.0, 232.0),
        (39.0, 154.0),
        (105.0, 154.0),
        (171.0, 154.0),
        (39.0, 76.0),
        (105.0, 76.0),
        (171.0, 76.0),
    ]

    with tempfile.TemporaryDirectory() as tmpdir, PdfPages(out_pdf) as pdf:
        tmp = Path(tmpdir)
        # Page 1: Box 1 (x4) + Box 2 (x4)
        fig1, ax1 = new_a4_page(
            "NUMBAT APRILTAGS — BOX 1 & BOX 2 (4 SIDES EACH, 50 × 50 mm)",
            "Page 1 of 2 (8 tags): Tape one tag onto each of the 4 sides of Box 1 (ID 1) and Box 2 (ID 2)",
        )
        p1_specs = [(1, s) for s in range(1, 5)] + [(2, s) for s in range(1, 5)]
        for (tid, side_idx), (cx, cy) in zip(p1_specs, slots_8):
            draw_tag(ax1, dictionary, tid, side_idx, cx, cy)
        pdf.savefig(fig1)
        render_and_verify(fig1, dictionary, [1] * 4 + [2] * 4, tmp / "boxes_4x4_p1.png")
        plt.close(fig1)

        # Page 2: Box 3 (x4) + Box 4 (x4) + HOME (ID 0)
        fig2, ax2 = new_a4_page(
            "NUMBAT APRILTAGS — BOX 3, BOX 4 & HOME STATION (50 × 50 mm)",
            "Page 2 of 2 (9 tags): 4 sides of Box 3 (ID 3), 4 sides of Box 4 (ID 4), + Home Station (ID 0)",
        )
        p2_specs = [(3, s) for s in range(1, 5)] + [(4, s) for s in range(1, 5)] + [(0, 1)]
        for (tid, side_idx), (cx, cy) in zip(p2_specs, slots_9):
            draw_tag(ax2, dictionary, tid, side_idx, cx, cy)
        pdf.savefig(fig2)
        render_and_verify(fig2, dictionary, [0] + [3] * 4 + [4] * 4, tmp / "boxes_4x4_p2.png")
        plt.close(fig2)

    print(f"Wrote {out_pdf} ({out_pdf.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
