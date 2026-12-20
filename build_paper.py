"""Builds index.html (the paper) from results.json.

Run:  python build_paper.py --handle <github-handle>
Every number and figure in the paper is read from results.json.
"""
import argparse
import json
import math
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
REPO = "the-loss-of-0"


def nice_ticks(vmax, n=4):
    if vmax <= 0:
        return [0, 1]
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    ticks, v = [], 0.0
    while v < vmax + step * 0.999:
        ticks.append(v)
        v += step
    return ticks


def num(v):
    if v == int(v):
        return f"{int(v):,}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def line_chart(points, xlabel, ylabel, label, tip, markers=False, zero_note=None, w=640, h=320):
    """One black line on a white ground. points = [(x, y)], ascending x."""
    ml, mr, mt, mb = 64, 20, 18, 46
    pw, ph = w - ml - mr, h - mt - mb
    xt = nice_ticks(max(x for x, _ in points))
    yt = nice_ticks(max(y for _, y in points))
    xmax, ymax = xt[-1], yt[-1]
    sx = lambda x: ml + pw * x / xmax
    sy = lambda y: mt + ph * (1 - y / ymax)

    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">']
    for t in yt:
        y = sy(t)
        if t:
            o.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        o.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end">{num(t)}</text>')
    for t in xt:
        x = sx(t)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{mt + ph}" y2="{mt + ph + 4}" class="axis"/>')
        o.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle">{num(t)}</text>')
    o.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}" class="axis"/>')
    o.append(f'<line x1="{ml}" x2="{ml}" y1="{mt}" y2="{mt + ph}" class="axis"/>')
    o.append(f'<text x="{ml + pw / 2}" y="{h - 6}" text-anchor="middle">{escape(xlabel)}</text>')
    o.append(f'<text transform="translate(14 {mt + ph / 2}) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>')

    d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f} {sy(y):.1f}" for i, (x, y) in enumerate(points))
    o.append(f'<path d="{d}" class="line"/>')
    for x, y in points:
        cx, cy = sx(x), sy(y)
        if zero_note and x == 0:
            o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" class="open"/>')
        elif markers:
            o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" class="dot"/>')
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="10" class="hit"><title>{escape(tip(x, y))}</title></circle>')
    if zero_note:
        o.append(f'<text x="{sx(0) + pw * 0.3:.1f}" y="{sy(0) - 12:.1f}" class="note">{escape(zero_note)}</text>')
    o.append("</svg>")
    return "".join(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handle", required=True)
    a = ap.parse_args()

    r = json.loads((HERE / "results.json").read_text())
    c, un, tr, si = r["config"], r["untrained"], r["trained"], r["silent_training"]
    assert un["zero_sum_is_exactly_zero"] and tr["zero_sum_is_exactly_zero"] and si["all_exactly_zero"]

    repo_url = f"https://github.com/{a.handle}/{REPO}"
    page_url = f"https://{a.handle}.github.io/{REPO}/"

    fig1 = line_chart(
        [(p["step"], p["mean_loss"]) for p in r["training_curve"]],
        "Training step", "Mean loss (nats per character)",
        "Mean training loss falling over training steps",
        lambda x, y: f"step {int(x)}: mean loss {y:.3f}",
    )

    def sweep_fig(res, name):
        pts = sorted((p["predicted"], p["sum_loss"]) for p in res["sweep"])
        return line_chart(
            pts, "Positions predicted", "Summed loss (nats)",
            f"{name} model: summed loss against number of positions predicted, reaching exactly 0 at 0 positions",
            lambda x, y: f"{int(x):,} predicted: summed loss {y:,.2f}",
            markers=True, zero_note="\u2190 0 predicted, loss 0", w=420, h=300,
        )

    def sweep_rows():
        rows = []
        for u, t in zip(un["sweep"], tr["sweep"]):
            rows.append(
                f"<tr><td>{u['predicted']:,}</td><td>{u['sum_loss']:,.4f}</td><td>{t['sum_loss']:,.4f}</td></tr>"
            )
        return "".join(rows)

    def curve_rows():
        return "".join(
            f"<tr><td>{p['step']}</td><td>{p['mean_loss']:.4f}</td></tr>" for p in r["training_curve"]
        )

    def result_row(res, name):
        return (
            f"<tr><th scope='row'>{name}</th>"
            f"<td>{res['full_sum_loss']:,.2f}</td><td>{res['full_mean_loss']:.4f}</td><td>{res['full_grad_norm']:,.2f}</td>"
            f"<td class='z'>{res['zero_sum_loss']}</td><td>undefined (NaN)</td><td class='z'>{res['zero_grad_norm']}</td></tr>"
        )

    subs = {
        "@@HANDLE@@": escape(a.handle),
        "@@REPO_URL@@": repo_url,
        "@@PAGE_URL@@": page_url,
        "@@PARAMS@@": f"{c['parameters']:,}",
        "@@LAYERS@@": str(c["n_layer"]),
        "@@HEADS@@": str(c["n_head"]),
        "@@DMODEL@@": str(c["d_model"]),
        "@@CONTEXT@@": str(c["context"]),
        "@@VOCAB@@": str(c["vocab"]),
        "@@LNV@@": f"{math.log(c['vocab']):.2f}",
        "@@CHARS@@": str(c["corpus_chars"]),
        "@@STEPS@@": str(c["steps"]),
        "@@BATCH@@": str(c["batch"]),
        "@@LR@@": str(c["lr"]),
        "@@SEED@@": str(c["seed"]),
        "@@TORCH@@": escape(c["torch"]),
        "@@PYTHON@@": escape(c["python"]),
        "@@POSITIONS@@": f"{un['positions']:,}",
        "@@UN_SUM@@": f"{un['full_sum_loss']:,.2f}",
        "@@UN_MEAN@@": f"{un['full_mean_loss']:.2f}",
        "@@TR_SUM@@": f"{tr['full_sum_loss']:,.2f}",
        "@@TR_MEAN@@": f"{tr['full_mean_loss']:.2f}",
        "@@SILENT_STEPS@@": str(si["steps"]),
        "@@SILENT_MOVE@@": str(si["max_weight_change"]),
        "@@ROW_UN@@": result_row(un, "Untrained"),
        "@@ROW_TR@@": result_row(tr, "Trained"),
        "@@FIG1@@": fig1,
        "@@FIG2A@@": sweep_fig(un, "Untrained"),
        "@@FIG2B@@": sweep_fig(tr, "Trained"),
        "@@SWEEP_ROWS@@": sweep_rows(),
        "@@CURVE_ROWS@@": curve_rows(),
    }
    html = (HERE / "paper.template.html").read_text(encoding="utf-8")
    for k, v in subs.items():
        html = html.replace(k, v)
    assert "@@" not in html, "unfilled placeholder"
    (HERE / "index.html").write_text(html, encoding="utf-8")
    print("wrote index.html", len(html), "bytes")


if __name__ == "__main__":
    main()
