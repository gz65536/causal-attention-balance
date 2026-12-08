"""Rebuild the interactive examples and the README figure from the paper's code."""
from itertools import permutations
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
from layout import make_plan, valid_pairs

TILE = 16
COLORS = ["#65ded5", "#b4a5ff", "#ffa785", "#dce78f"]
LETTERS = "ABCD"


def case(length, ranks, mode):
    shape = (2, 2, ranks // 4)
    if mode == "paired" and ranks == 4:
        candidates = [make_plan(length, shape, "native", TILE, placement)
                      for placement in permutations(range(ranks))]
        plan = min(candidates, key=lambda p: (valid_pairs(p.qi, p.kj, 2, 2).max(),
                                               tuple(2 * p.qi + p.kj)))
    else:
        plan = make_plan(length, shape, {"native": "native", "paired": "folded",
                                         "repair": "repaired"}[mode], TILE)
    cells = (2 * plan.qi + plan.kj)[::TILE]
    physical = plan.owner[::TILE]
    counts = valid_pairs(plan.qi, plan.kj, 2, 2).flatten().tolist()
    executed = [0] * 4
    for y, q in enumerate(cells):
        for k in cells[:y + 1]:
            executed[2 * (q // 2) + k % 2] += TILE ** 2
    start_rank = np.arange(length) // (length // ranks)
    return {"tileCells": cells.tolist(), "tileOwners": physical.tolist(),
            "valid": counts, "executed": executed,
            "moved": int(np.count_nonzero(plan.owner != start_rank))}


def read_timings():
    rows = []
    for folder in ["data", "replay", "acceptance"]:
        record = json.loads((ROOT / "research" / folder / "mpi_8r_L256_tile16.json").read_text())
        selected = [s for s in record["samples"] if s["kernel"] == "skip" and s["policy"] == "transpose"]
        values = {mode: [s["max_rank_ms"] for s in selected if s["mode"] == mode]
                  for mode in ("native", "folded")}
        assert all(len(series) == 7 for series in values.values())
        rows.append({name: statistics.median(series) for name, series in values.items()})
    return rows


def preview(data):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    fig = plt.figure(figsize=(14, 6.45), facecolor="#11212b")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 14), ylim=(0, 6.45))
    ax.set_axis_off()

    def label(x, y, text, size=12, color="#f1f4e9", weight="normal", ha="left"):
        ax.text(x, y, text, fontsize=size, color=color, fontweight=weight,
                ha=ha, va="center", fontfamily="DejaVu Sans")

    label(.48, 6.02, "Where does causal attention do its work?", 25, weight="bold")
    label(.50, 5.56, "8 CPU processes   /   256 tokens   /   16-token tiles   /   positions per attention head", 13, "#cfdbd9")
    for x, name, mode in [(0.52, "Contiguous groups", "native"), (7.2, "Folded groups", "paired")]:
        c = data["cases"]["8-256"][mode]
        label(x, 4.98, name, 18, weight="bold")
        cells = c["tileCells"]
        for t in range(8):
            cell = cells[2*t]
            ax.add_patch(FancyBboxPatch((x+t*.64, 4.30), .56, .35, boxstyle="round,pad=0.01,rounding_size=.055",
                                        color=COLORS[cell], linewidth=0))
            label(x+t*.64+.28, 4.47, LETTERS[cell], 10, "#10212b", "bold", "center")
        label(x, 4.01, "Input chunks in time order", 10, "#c1cfce")
        step = .145
        for y, q in enumerate(cells):
            for j, k in enumerate(cells):
                cell = 2*(q//2)+k%2
                ax.add_patch(Rectangle((x+j*step, 3.58-y*step), .128, .128,
                                       color=COLORS[cell] if j <= y else "#263740", linewidth=0))
        for i, count in enumerate(c["executed"]):
            cy = 3.52 - .54*i
            label(x+2.75, cy, LETTERS[i], 12, COLORS[i], "bold")
            ax.add_patch(Rectangle((x+3.02, cy-.055), 1.48, .11, color="#35454c", linewidth=0))
            ax.add_patch(Rectangle((x+3.02, cy-.055), 1.48*count/14848, .11, color=COLORS[i], linewidth=0))
            label(x+5.39, cy, f"{count:,}", 13, "#f4f5ec", "bold", "right")
        label(x, .92, "Peak cell", 12, "#b8cbc9")
        label(x+1.01, .92, f"{max(c['executed']):,}", 23, weight="bold")
    ax.plot([6.81, 6.81],[.76, 5.12], color="#3a4b50", linewidth=1)
    label(.50, .35, "Both layouts execute 34,816 positions per head and move zero input rows at the boundary.", 12, "#e3eadc")
    fig.savefig(ROOT / "figures" / "layout-comparison.png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    cases = {f"{n}-{length}": {mode: case(length, n, mode) for mode in ["native", "paired", "repair"]}
             for n in [4, 8] for length in [128, 256]}
    reference = cases["8-256"]
    assert reference["native"]["executed"] == [6656, 2560, 14848, 10752]
    assert reference["paired"]["executed"] == [8704] * 4
    assert reference["paired"]["moved"] == 0 and reference["repair"]["moved"] == 128
    assert max(cases["4-128"]["paired"]["valid"]) == 2576
    for key, layouts in cases.items():
        length = int(key.split("-")[1])
        for entry in layouts.values():
            assert sum(entry["valid"]) == length*(length+1)//2
            assert sum(entry["executed"]) == (length//TILE)*(length//TILE+1)//2*TILE**2
    data = {"tile": TILE, "cases": cases, "timings": read_timings()}
    text = "// Generated from research/layout.py and the archived MPI timing samples.\n"
    text += "globalThis.CAUSAL_WORK = " + json.dumps(data, separators=(",", ":")) + ";\n"
    (ROOT / "docs" / "cases.js").write_bytes(text.encode("utf-8"))
    preview(data)
    site = ROOT / "docs"
    index = site / "index.html"
    css = (site / "style.css").read_bytes()
    revision = sha256(css).hexdigest()[:12]
    stylesheet = f'<link rel="stylesheet" href="style.css?rev={revision}">'
    html, links = re.subn(r'<link rel="stylesheet" href="style\.css(?:\?rev=[0-9a-f]+)?">',
                         stylesheet, index.read_text(encoding="utf-8"))
    if links != 1:
        raise ValueError("Expected one explorer stylesheet link")
    index.write_bytes(html.encode("utf-8"))
    single = html.replace('<html lang="en">', '<html lang="en" data-standalone="true">')
    single = single.replace(stylesheet, '<style>\n' + css.decode("utf-8") + '\n</style>')
    # Inline scripts execute immediately, so mount them after the page's controls.
    scripts = []
    for name in ("cases.js", "explorer.js"):
        single = single.replace(f'<script defer src="{name}"></script>', '')
        scripts.append('<script>\n' + (site / name).read_text(encoding="utf-8") + '\n</script>')
    single = single.replace('</body>', '\n'.join(scripts) + '\n</body>')
    (ROOT / 'causal-attention-explorer.html').write_bytes(single.encode('utf-8'))


if __name__ == "__main__":
    main()
