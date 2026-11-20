"""Sinh các biểu đồ cho docs/eda/data-analysis.vi.md vào docs/eda/figures/.

Chạy trong container:  python src/eda_figures.py
"""
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = Path("Data")
OUT = Path("docs/eda/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3})
COL = {"MF": "#1f77b4", "BP": "#d62728", "CC": "#2ca02c"}


def read_fasta_lengths(path):
    lens, cur = [], 0
    for line in open(path):
        if line.startswith(">"):
            if cur:
                lens.append(cur)
            cur = 0
        else:
            cur += len(line.strip())
    lens.append(cur)
    return np.array(lens)


def parse_obo(path):
    parents, ns, cur = defaultdict(set), {}, None
    for line in open(path):
        line = line.strip()
        if line == "[Term]":
            cur = {"id": None}
        elif line.startswith("[") and line.endswith("]"):
            cur = None
        elif cur is not None:
            if line.startswith("id: "):
                cur["id"] = line[4:]
            elif line.startswith("namespace: "):
                ns[cur["id"]] = line[11:]
            elif line.startswith("is_a: "):
                parents[cur["id"]].add(line[6:].split()[0])
            elif line.startswith("relationship: part_of "):
                parents[cur["id"]].add(line.split()[2])
    return parents, ns


tl = read_fasta_lengths(D / "Train/train_sequences.fasta")
el = read_fasta_lengths(D / "Test/testsuperset.fasta")
terms = pd.read_csv(D / "Train/train_terms.tsv", sep="\t")
terms["asp"] = terms.aspect.map({"F": "MF", "P": "BP", "C": "CC"})
tax = pd.read_csv(D / "Train/train_taxonomy.tsv", sep="\t", header=None, names=["id", "taxon"])
te_tax = pd.read_csv(D / "Test/testsuperset-taxon-list.tsv", sep="\t")
ia = pd.read_csv(D / "IA.tsv", sep="\t", header=None, names=["term", "ia"]).set_index("term")["ia"]
parents, ns = parse_obo(D / "Train/go-basic.obo")
names = dict(zip(te_tax.ID, te_tax.Species))

# ---- Hình 1: độ dài sequence
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
bins = np.linspace(0, 2000, 81)
ax[0].hist(np.clip(tl, 0, 2000), bins, alpha=.6, density=True, label="train")
ax[0].hist(np.clip(el, 0, 2000), bins, alpha=.5, density=True, label="test")
ax[0].axvline(1022, color="k", ls="--", label="window ESM2 (1022)")
ax[0].set(title="Distribution độ dài sequence (cắt ở 2000 aa)", xlabel="độ dài (aa)", ylabel="density"); ax[0].legend()
lb = np.linspace(np.log10(2), np.log10(40000), 70)
ax[1].hist(np.log10(tl), lb, alpha=.6, density=True, label="train")
ax[1].hist(np.log10(el), lb, alpha=.5, density=True, label="test")
ax[1].axvline(np.log10(1022), color="k", ls="--")
ax[1].set(title="Distribution log10(độ dài)", xlabel="log10(aa)"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT / "01_seq_length.png"); plt.close()

# ---- Hình 2: số term mỗi protein (gốc) theo aspect
fig, ax = plt.subplots(figsize=(7, 4))
for a, g in terms.groupby("asp"):
    ax.hist(np.clip(g.groupby("EntryID").size(), 0, 40), bins=np.arange(0, 42) - .5,
            alpha=.5, label=a, color=COL[a])
ax.set(title="Số term gốc (chưa propagation) mỗi protein, theo aspect (cắt ở 40)",
       xlabel="số term / protein", ylabel="số protein"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "02_terms_per_protein.png"); plt.close()

# ---- Hình 3: frequency term theo hạng (log-log)
fig, ax = plt.subplots(figsize=(7, 4.5))
stats3 = {}
for a, g in terms.groupby("asp"):
    f = np.sort(g.groupby("term").size().values)[::-1]
    ax.loglog(np.arange(1, len(f) + 1), f, label=f"{a} ({len(f):,} term)", color=COL[a])
    stats3[a] = (len(f), int((f < 5).sum()), int((f >= 50).sum()))
ax.axhline(5, color="gray", ls=":"); ax.axhline(50, color="gray", ls="--")
ax.set(title="Frequency term theo hạng (log-log)", xlabel="hạng của term", ylabel="số protein có term"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "03_term_frequency_rank.png"); plt.close()

# ---- Hình 4: số aspect mỗi protein
cov = terms.groupby("EntryID").asp.nunique().value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5.5, 4))
bars = ax.bar(["1 aspect", "2 aspect", "3 aspect\n(nhóm PK)"], cov.values, color=["#999", "#777", "#333"])
for b, v in zip(bars, cov.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom")
ax.set(title="Số aspect có label mỗi protein", ylabel="số protein")
plt.tight_layout(); plt.savefig(OUT / "04_aspects_per_protein.png"); plt.close()

# ---- Propagation label
anc = {}


def ancestors(t):
    if t in anc:
        return anc[t]
    s = set()
    for p in parents.get(t, ()):
        s.add(p)
        s |= ancestors(p)
    anc[t] = frozenset(s)
    return anc[t]


prop = defaultdict(set)
for p, t in zip(terms.EntryID, terms.term):
    prop[p].add(t)
    prop[p] |= ancestors(t)
raw_n = terms.groupby("EntryID").size()
prop_n = pd.Series({p: len(s) for p, s in prop.items()})
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(np.clip(raw_n, 0, 250), bins=125, alpha=.6, label="gốc")
ax.hist(np.clip(prop_n, 0, 250), bins=125, alpha=.6, label="sau propagation lên root")
ax.axvline(prop_n.quantile(.99), color="k", ls="--", label=f"p99 = {prop_n.quantile(.99):.0f}")
ax.set(title="Số term mỗi protein: trước và sau propagation (cắt ở 250)", xlabel="số term / protein", ylabel="số protein")
ax.legend(); plt.tight_layout(); plt.savefig(OUT / "05_propagation.png"); plt.close()

# ---- IA
ptab = pd.DataFrame([(p, t) for p, s in prop.items() for t in s], columns=["EntryID", "term"])
freq = ptab.groupby("term").size().sort_values(ascending=False)
iaf = ia.reindex(freq.index).fillna(0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(ia[ia > 0], bins=60, color="#555")
ax[0].set(title="Distribution IA của các term có IA > 0", xlabel="IA", ylabel="số term")
ax[1].scatter(freq.values, iaf.values, s=3, alpha=.25)
ax[1].set(xscale="log", title="IA so với frequency term (train, sau propagation)",
          xlabel="số protein có term (log)", ylabel="IA")
plt.tight_layout(); plt.savefig(OUT / "06_ia.png"); plt.close()
corr = np.corrcoef(np.log(freq.values), iaf.values)[0, 1]

# ---- Coverage điểm IA của top-K
asp_map = {"molecular_function": "MF", "biological_process": "BP", "cellular_component": "CC"}
ptab["asp"] = ptab.term.map(lambda t: asp_map.get(ns.get(t)))
ptab["ia"] = ptab.term.map(ia).fillna(0)
fig, ax = plt.subplots(figsize=(7, 4.5))
ks = [100, 250, 500, 1000, 1500, 2000, 3000, 5000, 8000]
rows = {}
for a, g in ptab.dropna(subset=["asp"]).groupby("asp"):
    mass = g.groupby("term").ia.sum()
    order = g.groupby("term").size().sort_values(ascending=False).index
    cum = np.cumsum(mass.reindex(order).values) / mass.sum()
    ax.plot(np.arange(1, len(cum) + 1), cum, label=a, color=COL[a])
    rows[a] = {k: float(cum[min(k, len(cum)) - 1]) for k in ks}
ax.set(xscale="log", title="Coverage điểm IA khi giữ K term phổ biến nhất",
       xlabel="K (số term, log)", ylabel="tỉ lệ điểm IA được phủ")
ax.axvline(1500, color="gray", ls=":"); ax.legend(); ax.set_ylim(0, 1.02)
plt.tight_layout(); plt.savefig(OUT / "07_ia_coverage_topk.png"); plt.close()

# ---- Taxonomy
vc = tax.taxon.value_counts()
top = vc.head(15)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].barh([names.get(t, str(t))[:34] for t in top.index][::-1], top.values[::-1], color="#4c72b0")
ax[0].set(title="15 loài nhiều protein nhất trong train", xlabel="số protein")
hdr = Counter(int(l.split()[1]) for l in open(D / "Test/testsuperset.fasta") if l.startswith(">"))
shared = set(hdr) & set(tax.taxon)
n_sh = sum(hdr[t] for t in shared)
n_tot = sum(hdr.values())
lab = ["loài đã có\ntrong train", "loài chưa có\ntrong train"]
sp = [len(shared), len(hdr) - len(shared)]
pr = [n_sh, n_tot - n_sh]
x = np.arange(2)
ax[1].bar(x - .18, sp, .36, color="#4c72b0", label="số loài")
ax[1].set_ylabel("số loài"); ax[1].set_xticks(x); ax[1].set_xticklabels(lab)
ax2 = ax[1].twinx(); ax2.grid(False)
ax2.bar(x + .18, pr, .36, color="#dd8452", label="số protein test"); ax2.set_ylabel("số protein test")
for i in range(2):
    ax[1].text(x[i] - .18, sp[i], f"{sp[i]:,}", ha="center", va="bottom", fontsize=8)
    ax2.text(x[i] + .18, pr[i], f"{pr[i]:,}\n({pr[i] / n_tot:.0%})", ha="center", va="bottom", fontsize=8)
ax[1].set(title="Loài (xanh) và protein (cam) của test theo việc loài có trong train")
plt.tight_layout(); plt.savefig(OUT / "08_taxonomy.png"); plt.close()

print("FIGS", sorted(p.name for p in OUT.iterdir()))
print("len medians", np.median(tl), np.median(el), "p95", np.percentile(tl, 95), np.percentile(el, 95))
print("stats3 (terms, <5, >=50)", stats3)
print("cov", cov.to_dict())
print("raw", raw_n.describe().round(1).to_dict())
print("prop", prop_n.describe().round(1).to_dict(), "p99", prop_n.quantile(.99))
print("corr", round(corr, 3), "ia>0 median", float(ia[ia > 0].median()), "max", float(ia.max()), "n>0", int((ia > 0).sum()))
print("topk", {a: {k: round(v, 3) for k, v in r.items()} for a, r in rows.items()})
print("tax", len(shared), len(hdr), n_sh, sum(hdr.values()), "top15 share", round(top.sum() / len(tax), 3))
