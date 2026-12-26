#!/usr/bin/env python3
"""plots.py -- τα γραφήματα και οι πίνακες της αναφοράς, από το times.csv.
(Τα κείμενα μέσα στα γραφήματα και στους πίνακες είναι στα αγγλικά.)

    python3 plots.py                      (times.csv και logs/ στον ίδιο φάκελο)
    python3 plots.py --csv times.csv --logs logs src/done --out figs

Βγάζει στο figs/:
    scaling.png    χρόνος ως προς p, Parts 1, 2, 3 (personal, 2 πυρήνες/διεργασία, thread ON)
    speedup.png    Part 1 / Part 2 και Part 1 / Part 3, με το θεωρητικό 2p/(p+1)
    reduce.png     Part 2: Reduce_scatter, Part 3: επιστροφή, ως προς p
    tile.png       χρόνος ως προς το μέγεθος του tile (128 διεργασίες x 1 πυρήνα)
    memory.png     μνήμη μιας τυπικής διεργασίας ως προς p (από τα logs)
    tables.md      όλοι οι πίνακες της αναφοράς, σε Markdown

Χρειάζεται: pandas, matplotlib (pip install pandas matplotlib).
Όπου υπάρχουν πολλές εκτελέσεις του ίδιου πράγματος, τα γραφήματα δείχνουν
κάθε εκτέλεση ως κουκκίδα και τη διάμεσο ως γραμμή.
"""
import argparse, glob, os, re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# Χρώματα: σταθερά ανά part (ίδιο χρώμα για το ίδιο part σε όλα τα γραφήματα)
PART_COLOR = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
PART_NAME  = {1: "Part 1", 2: "Part 2", 3: "Part 3"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAISS = {"mnist": 1.9, "sift1m": 171.0, "gist1m": 381.0}   # η εκφώνηση, 128 διεργασίες

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 150,
})


def load(csv):
    df = pd.read_csv(csv)
    for c in ["part", "p", "thread", "tile"]:
        df[c] = df[c].astype("Int64")
    return df


def personal_scaling(df):
    """personal, normal, thread ON, tile 256, p <= 64: όλες οι διατάξεις 2 πυρήνων/διεργασία"""
    s = df[(df.data == "personal") & (df["mode"] == "normal") & (df.thread == 1)
           & (df.tile == 256) & (df.p <= 64)]
    return s


def runs_and_median(ax, x, y, color, label):
    ax.plot(x, y, "o", color=color, alpha=0.35, markersize=4, markeredgewidth=0)
    med = pd.DataFrame({"x": x, "y": y}).groupby("x").y.median()
    ax.plot(med.index, med.values, "-o", color=color, linewidth=2, markersize=6, label=label)
    return med


def label_end(ax, med, color, text, dy=0):
    ax.annotate(text, (med.index[-1], med.values[-1]), xytext=(6, dy),
                textcoords="offset points", color=INK, fontsize=9, va="center")


def plain_log_y(ax):
    """λογαριθμικός άξονας y με απλούς αριθμούς (1, 2, 5, 10, 20, ...) αντί για 2x10^1"""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def log2_axis(ax, ps):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps)
    ax.set_xticklabels([str(p) for p in ps])
    ax.minorticks_off()


def fig_scaling(df, out):
    s = personal_scaling(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    meds = {}
    for part in (1, 2, 3):
        t = s[s.part == part]
        if t.empty: continue
        meds[part] = runs_and_median(ax, t.p, t.total, PART_COLOR[part], PART_NAME[part])
        label_end(ax, meds[part], PART_COLOR[part], PART_NAME[part], dy={1: 6, 2: 0, 3: -8}[part])
    if 1 in meds:                                  # ιδανική κλιμάκωση από το μικρότερο p του Part 1
        p0 = meds[1].index[0]; t0 = meds[1].values[0]
        ps = list(meds[1].index)
        ax.plot(ps, [t0 * p0 / p for p in ps], "--", color=INK2, linewidth=1, label="ideal (Part 1)")
    ps = sorted(s.p.unique())
    log2_axis(ax, ps)
    plain_log_y(ax)
    ax.set_xlabel("processes p (2 cores each)")
    ax.set_ylabel("time (s)")
    ax.set_title("personal: time vs. number of processes", loc="left")
    ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "scaling.png")); plt.close(fig)
    return meds


def fig_speedup(meds, out):
    if 1 not in meds: return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ps = list(meds[1].index)
    ax.plot(ps, [2 * p / (p + 1) for p in ps], "--", color=INK2, linewidth=1, label="theoretical 2p/(p+1)")
    for part in (2, 3):
        if part not in meds: continue
        common = [p for p in ps if p in meds[part].index]
        r = [meds[1][p] / meds[part][p] for p in common]
        ax.plot(common, r, "-o", color=PART_COLOR[part], linewidth=2, markersize=6,
                label=f"Part 1 / {PART_NAME[part]}")
    log2_axis(ax, ps)
    ax.set_ylim(1, 2.1)
    ax.set_xlabel("processes p")
    ax.set_ylabel("speedup over Part 1")
    ax.set_title("personal: speedup over Part 1 (medians)", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "speedup.png")); plt.close(fig)


def fig_reduce(df, out):
    s = personal_scaling(df)
    s = s[s.part.isin([2, 3]) & s.reduce.notna()]
    if s.empty: return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    names = {2: "Part 2: Reduce_scatter", 3: "Part 3: return of the lists"}
    for part in (2, 3):
        t = s[s.part == part]
        if t.empty: continue
        med = runs_and_median(ax, t.p, t.reduce, PART_COLOR[part], names[part])
        label_end(ax, med, PART_COLOR[part], names[part])
    log2_axis(ax, sorted(s.p.unique()))
    plain_log_y(ax)
    ax.set_xlabel("processes p")
    ax.set_ylabel("time (s)")
    ax.set_title("Merging the answers at the end (personal)", loc="left")
    ax.legend(loc="upper left")
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)       # χώρος για τις ετικέτες στο τέλος
    fig.tight_layout(); fig.savefig(os.path.join(out, "reduce.png")); plt.close(fig)


def fig_tile(df, out):
    s = df[(df.data == "personal") & (df.part == 1) & (df["mode"] == "normal") & (df.p == 128)]
    if s.tile.nunique() < 2: return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(s.tile, s.total, "o", color=PART_COLOR[1], alpha=0.35, markersize=4, markeredgewidth=0)
    med = s.groupby("tile").total.median()
    ax.plot(med.index, med.values, "-o", color=PART_COLOR[1], linewidth=2, markersize=6, label="total time")
    for tile, kb in [(256, "G = 512 KB: fits in L2"), (1024, "G = 8 MB")]:
        if tile in med.index:
            ax.annotate(kb, (tile, med[tile]), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
    log2_axis(ax, sorted(s.tile.unique()))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("tile size (TILE x TILE)")
    ax.set_ylabel("time (s)")
    ax.set_title("Part 1, personal, 128 processes x 1 core", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "tile.png")); plt.close(fig)


MEM_RE = re.compile(r"# memory before output.*others max\s+([\d.]+)\s+rank 0\s+([\d.]+)")
CSV_RE = re.compile(r"^\d+,\d+,")


def read_memory(dirs):
    """Η μνήμη ΔΕΝ είναι στο times.csv: τη διαβάζουμε από τα .out. Σε κάθε εκτέλεση
    η γραμμή '# memory before output' τυπώνεται πριν από τη γραμμή CSV της."""
    rows, seen = [], set()
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.out"))):
            if os.path.basename(f).startswith("test_"): continue   # τα tests έχουν μικρό n
            pending = None
            for line in open(f, errors="replace"):
                m = MEM_RE.search(line)
                if m: pending = (float(m.group(1)), float(m.group(2))); continue
                if CSV_RE.match(line) and pending:
                    v = line.strip().split(",")
                    key = (v[0], v[1])
                    if key not in seen:
                        seen.add(key)
                        rows.append(dict(job=v[0], step=v[1], data=v[2], part=int(v[3]), p=int(v[4]),
                                         thread=int(v[5]), mode=v[7], tile=int(v[10]),
                                         others_max=pending[0], rank0=pending[1]))
                    pending = None
    return pd.DataFrame(rows)


def fig_memory(mem, out):
    if mem.empty: return None
    s = mem[(mem.data == "personal") & (mem["mode"] == "normal") & (mem.p <= 64)]
    if s.empty: return None
    fig, ax = plt.subplots(figsize=(6, 3.8))
    meds = {}
    for part in (1, 2, 3):
        t = s[s.part == part]
        if t.empty: continue
        meds[part] = runs_and_median(ax, t.p, t.others_max, PART_COLOR[part], PART_NAME[part])
        label_end(ax, meds[part], PART_COLOR[part], PART_NAME[part], dy={1: -7, 2: 0, 3: 7}[part])
    log2_axis(ax, sorted(s.p.unique()))
    ax.set_ylim(bottom=0)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.6)
    ax.set_xlabel("processes p")
    ax.set_ylabel("peak memory (MB)")
    ax.set_title("personal: peak memory of a typical process (not rank 0), before output",
                 loc="left", fontsize=9.5)
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "memory.png")); plt.close(fig)
    return s.groupby(["p", "part"]).others_max.median().unstack()


def md(df, floatfmt="{:.2f}"):
    """πίνακας Markdown χωρίς άλλες βιβλιοθήκες"""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for i, row in df.iterrows():
        cells = [floatfmt.format(x) if isinstance(x, float) and pd.notna(x) else ("" if pd.isna(x) else str(x))
                 for x in row]
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


def tables(df, mem_tab, out):
    T = []
    s = personal_scaling(df)
    t = s.groupby(["p", "part"]).total.median().unstack()
    t.columns = [PART_NAME[c] for c in t.columns]
    T.append("## Scaling, personal (median time in s, 2 cores per process, progress thread on, tile 256)\n\n" + md(t))

    r = s[s.part.isin([2, 3])].groupby(["p", "part"]).reduce.median().unstack()
    r.columns = ["Part 2: Reduce_scatter" if c == 2 else "Part 3: return" for c in r.columns]
    T.append("## Merging the answers at the end (median, s)\n\n" + md(r, "{:.3f}"))

    d = df[(df["mode"] == "normal") & (df.data.isin(["mnist", "sift1m", "gist1m", "personal"]))
           & (df.p == 64) & (df.thread == 1) & (df.tile == 256)]
    dt = d.groupby(["data", "part"]).total.median().unstack()
    dt.columns = [PART_NAME[c] for c in dt.columns]
    dt["FAISS (128 processes)"] = [FAISS.get(x, float("nan")) for x in dt.index]
    T.append("## Data sets, 64 processes x 2 cores, progress thread on (median, s)\n\n" + md(dt))

    o = df[(df["mode"] == "normal") & (df.part == 1) & (df.p == 128) & (df.tile == 256)
           & (df.data.isin(["mnist", "sift1m", "personal"]))]
    if not o.empty:
        ot = o.groupby("data").total.median().to_frame("Part 1, 128 x 1, thread off")
        ot["FAISS (128 processes)"] = [FAISS.get(x, float("nan")) for x in ot.index]
        T.append("## Part 1 with 128 processes x 1 core (median, s)\n\n" + md(ot))

    # πόση επικοινωνία κρύβεται (Part 1): κάθε (job, thread) με normal, comm, comp
    h = []
    for (job, th), g in df[df.part == 1].groupby(["job", "thread"]):
        modes = g.set_index("mode")
        if not {"normal", "comm", "comp"} <= set(modes.index): continue
        n_, c_, k_ = (float(modes.loc[m, "total"]) for m in ("normal", "comm", "comp"))
        h.append(dict(job=job, data=g.data.iloc[0], p=int(g.p.iloc[0]), thread=int(th),
                      tile=int(g.tile.iloc[0]), normal=n_, comm=c_, comp=k_,
                      hidden=(k_ + c_ - n_) / c_ if c_ > 0 else float("nan"),
                      comm_share=c_ / n_))
    if h:
        ht = pd.DataFrame(h).set_index("job")
        T.append("## Part 1: fraction of communication hidden, (comp + comm - normal) / comm\n\n"
                 "Values outside [0, 1] mean the run-to-run noise is larger than the communication itself.\n\n"
                 + md(ht))

    rep = s[(s.part == 3) & (s.p == 64)].total
    if len(rep) >= 3:
        T.append("## Part 3, personal, p = 64: run-to-run variation\n\n"
                 f"{len(rep)} runs: mean {rep.mean():.2f} s, standard deviation {rep.std():.2f} s "
                 f"({100 * rep.std() / rep.mean():.1f}%), min {rep.min():.2f}, max {rep.max():.2f}")

    th = df[(df.part == 1) & (df.data == "personal") & (df.p == 64) & (df["mode"] == "normal")]
    pairs = th.pivot_table(index="job", columns="thread", values="total", aggfunc="median").dropna()
    if not pairs.empty:
        pairs.columns = [f"thread {c}" for c in pairs.columns]
        pairs["thread 1 / thread 0"] = pairs["thread 1"] / pairs["thread 0"]
        T.append("## Part 1, personal, 64 x 2: with and without the progress thread, same job (s)\n\n" + md(pairs))

    if mem_tab is not None:
        mt = mem_tab.copy(); mt.columns = [PART_NAME[c] for c in mt.columns]
        T.append("## Peak memory of a typical process (not rank 0), personal (MB, before output)\n\n" + md(mt, "{:.0f}"))

    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("# Tables from times.csv\n\n" + "\n\n".join(T) + "\n")


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--csv", default=os.path.join(here, "times.csv"))
    ap.add_argument("--logs", nargs="*", default=[os.path.join(here, "logs"), os.path.join(here, "src", "done")])
    ap.add_argument("--out", default=os.path.join(here, "figs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.csv)
    meds = fig_scaling(df, a.out)
    fig_speedup(meds, a.out)
    fig_reduce(df, a.out)
    fig_tile(df, a.out)
    mem_tab = fig_memory(read_memory(a.logs), a.out)
    tables(df, mem_tab, a.out)
    print("wrote", ", ".join(sorted(os.listdir(a.out))), "in", a.out)


if __name__ == "__main__":
    main()
