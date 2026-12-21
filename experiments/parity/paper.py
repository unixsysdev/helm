"""Generate the working paper from the saved measurements using ReportLab."""

import csv
import json
import os
import sys
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor as C
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

BASE = Path(__file__).resolve().parent
R = BASE / "results"


def records(stem):
    with (R / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def select(stem, **kw):
    return [r for r in records(stem) if all(r[k] == str(v) for k, v in kw.items())]


def one(stem, **kw):
    a = select(stem, **kw)
    assert len(a) == 1
    return a[0]


def pct(v, dec=1):
    return f"{100 * float(v):.{dec}f}"


for n, f in [
    ("Text", "Serif-Regular"),
    ("Strong", "Serif-Bold"),
    ("UI", "Sans-Regular"),
    ("Bold", "Sans-Bold"),
    ("Mono", "Mono-Regular"),
]:
    fm.registerFont(
        TTFont(
            n,
            str(
                Path(os.getenv("LIBERATION_DIR", "/usr/share/fonts/liberation"))
                / ("Liberation" + f + ".ttf")
            ),
        )
    )
fm.registerFontFamily("Text", normal="Text", bold="Strong")
W, H = A4
L = 47
B = W - L
D = B - L
ink = "#102137"
teal = "#006659"
hot = "#a64737"
line = "#ccd8df"
muted = "#465c71"
pale = "#edf5f2"
url = "https://unixsysdev.github.io/helm/parity/"
repo = "https://github.com/unixsysdev/helm/tree/parity-trap/experiments/parity"
c = canvas.Canvas(
    sys.argv[1] if len(sys.argv) > 1 else "The-Parity-Trap.pdf",
    pagesize=A4,
    invariant=1,
)
c.setTitle("The Parity Trap | Curvature Lab, Sinorom")
c.setAuthor("Curvature Lab · Sinorom")


def txt(x, y, s, size=10, font="UI", col=ink, align="left"):
    c.setFillColor(C(col))
    c.setFont(font, size)
    fn = {
        "left": c.drawString,
        "right": c.drawRightString,
        "center": c.drawCentredString,
    }[align]
    fn(x, H - y, str(s))


def rect(x, y, w, h, col):
    c.setFillColor(C(col))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def link(x, y, label, dest, sz=9, col=teal):
    txt(x, y, label, sz, "Bold", col)
    c.linkURL(
        dest,
        (x, H - y - 3, x + fm.stringWidth(label, "Bold", sz), H - y + sz + 2),
        relative=0,
        thickness=0,
    )


def start(n, tag, title):
    global y, page
    page = n
    link(L, 39, "SINOROM    /    CURVATURE LAB", "https://sinorom.ro/", 9)
    txt(B, 39, "HELM     /     02      ·      " + tag, 8.5, "Mono", muted, "right")
    rect(L, 51, D, 0.7, line)
    y = 80
    if title:
        txt(L, y + 14, title, 25, "Strong")
        y += 34


def end():
    print(page, round(y))
    assert y < 792, (page, y)
    rect(L, 797, D, 0.65, line)
    txt(
        L,
        815,
        "Working paper     /     21 December 2026     /     v1",
        8.5,
        "UI",
        muted,
    )
    link(338, 815, "Demo", url, 8.5)
    link(382, 815, "Source and results", repo, 8.5)
    txt(B, 815, f"{page:02d}   /   07", 8.5, "Mono", muted, "right")
    c.showPage()


def para(s, size=11.4, gap=11, font="Text", col=ink):
    global y
    q = Paragraph(
        s,
        ParagraphStyle(
            "p",
            fontName=font,
            fontSize=size,
            textColor=C(col),
            leading=(1.29 if page == 6 else 1.33) * size,
            splitLongWords=False,
        ),
    )
    _, h = q.wrap(D, 2000)
    q.drawOn(c, L, H - y - h)
    y += h + gap - (2 if page == 6 else 0)


def sub(s):
    global y
    y += 6
    txt(L, y + 10, s, 13.4, "Bold", teal)
    y += 21


def caption(s):
    para(s, 9.3, 12, "UI", muted)


def box(s):
    global y
    rect(L, y, D, 30, pale)
    txt(L + 13, y + 19, s, 10.4, "Mono", teal)
    y += 41


def table(head, body, widths, row=20, size=10, hilite=None):
    global y
    widths = [x * D / sum(widths) for x in widths]
    for j, v in enumerate([head] + body):
        assert len(v) == len(widths)
        rect(
            L,
            y,
            D,
            row,
            ink
            if not j
            else pale
            if j == hilite
            else "#f1f4f7"
            if j % 2 == 0
            else "#ffffff",
        )
        x = L
        for i, (w, s) in enumerate(zip(widths, v)):
            f = "Bold" if not j or j == hilite else "UI"
            sz = size - 0.6 if not j else size
            assert fm.stringWidth(str(s), f, sz) <= w - 11, (s, w)
            txt(
                x + 7 if i == 0 else x + w - 7,
                y + row * 0.67,
                s,
                sz,
                f,
                "#ffffff" if not j else ink,
                "left" if i == 0 else "right",
            )
            x += w
        y += row
    rect(L, y, D, 0.6, line)
    y += 9


def first():
    global y
    start(1, "RESEARCH NOTE", "")
    txt(L, 116, "The Parity Trap", 44, "Strong")
    txt(L, 149, "How an error at every node disappears on even paths", 17, "UI", teal)
    txt(
        L,
        179,
        "Curvature Lab, a Sinorom project     ·     Working paper     ·     Synthetic program execution",
        10,
        "UI",
        muted,
    )
    y = 205
    para(
        "<b>Abstract.</b> A neural program evaluator can score perfectly on longer inputs while applying the wrong operation at every step. We train tiny students on trees where the selected leaf is four edges from the root. Two Boolean rules fit all training answers. One copies the selected child. The other flips its bit at each node. A trained 16-parameter model realizes the second rule. It answers every tested 12-hop program correctly and every 13-hop program incorrectly. A bound on its eight learned conditional distributions proves this behavior for any selected path through 150 hops in exact arithmetic."
    )
    para(
        "The example came from a test of whether curved composition improves depth extrapolation. That hypothesis missed our decision threshold. We then isolated the parity ambiguity, changed one operator at fixed tree shape and tested targeted changes to the training set. The example is selected for analysis. Its frequency and the aggregate geometry comparison are reported separately."
    )
    y += 4
    rect(L, y, D, 162, ink)
    txt(
        L + 15,
        y + 20,
        "STRICT PAIR ACCURACY    /    16 LEAVES    /    DRAW 0, SEED 307",
        9,
        "Mono",
        "#d3e2f5",
    )
    cert = json.loads((R / "certificate.json").read_text())["cases"][0]
    for i, v in enumerate(cert["scores"]):
        x = L + 49 + i * 44.5
        h = 72 if v else 3
        col = "#d2f582" if v else "#ffa18c"
        rect(x, y + 110 - h, 28, h, col)
        txt(x + 14, y + 105 - h, pct(v, 0) + "%", 8.6, "Bold", col, "center")
        txt(x + 14, y + 126, i + 4, 9, "Mono", "#ffffff", "center")
    txt(
        L + D / 2, y + 149, "Selected path length in hops", 9, "UI", "#e2e7fb", "center"
    )
    y += 173
    caption(
        "Figure 1. Each mark covers 128 new pairs. The two programs in a pair exchange unequal leaves and have different answers. The model must get both right. All 256 individual answers per depth follow the same alternation. These scores describe one categorical student."
    )
    sub("How common was the error?")
    para(
        "In the first categorical sweep, 4 of 48 fits learned the full flipped table, all from one initialization. In a separate sweep of 24 new initializations across the same six data draws, 23 of 144 fits learned it. The original two deep conditions both had even selected paths. A single additional odd condition exposes an error they cannot detect."
    )
    para(
        "<b>Scope.</b> The students receive the correct parse. The proof concerns a tied, categorical transition model. It makes no claim about the internal rule of Qwen or about arbitrary language reasoning.",
        10.6,
    )
    end()


def design():
    start(2, "METHOD", "1    What the students see")
    para(
        "The original HELM question concerns the value of hyperbolic geometry in a small student. This study tests a narrower intervention. We change how two messages combine in a neural tree interpreter. We train separate students per grammar and score execution of generated expressions. We do not train a language model or reproduce the earlier retrieval study."
    )
    sub("Programs and counterfactuals")
    table(
        ["Task", "Primitives on children x and y", "Alphabet", "Unordered overlap¹"],
        [
            ["Route", "(x,y)[0] or (x,y)[1]", "2 values", "0 / 512"],
            ["Extrema", "min(x,y) or max(x,y)", "2 values", "247 / 512"],
            ["Residue", "(2x+y) mod 5 or (x+3y) mod 5", "5 values", "0 / 512"],
        ],
        [82, 194, 88, 135],
    )
    caption(
        "¹ Shallow test programs matching any full training draw after canonicalizing commutative operators. No ordered duplicates across blocks. Both primary deep tests have zero canonical overlap."
    )
    para(
        "We generate an ordered binary shape by sampling uniformly among feasible child size and height triples at each fork. This does not sample uniformly over trees. On a maximum-depth path, we choose route operators to select that leaf, or extrema operators to make the sibling neutral. For residue, each leaf coefficient is nonzero modulo five. We exchange two unequal leaves including the selected leaf and retain pairs whose answers differ. Pair order is randomized. A bag of tokens must fail at least one member. CPython and a separate interpreter agree on every answer in the main corpora."
    )
    para(
        "Six disjoint training draws contain 256 pairs each at eight leaves and depth four, with nested budgets of 16, 64 and 256 pairs. Validation uses 128 separate shallow pairs. Each test condition has 256 strict pairs plus 256 separate unconditioned programs. The latter do not force a maximum-depth route. Scores on those examples are individual accuracies."
    )
    box("Leaves / depth     8/4     8/6     16/4     16/8     32/5     32/12")
    caption(
        "The planned 8/7 skew condition was infeasible for the extrema swap. We replaced it with 8/6 before scoring. The pair constraint would otherwise require every sibling on that path to be neutral."
    )
    sub("One geometric change")
    para(
        "Each operator has a left affine map and a right linear map. Let u and v be the resulting vectors. E applies coordinate tanh to u + v. F and H first map each message z to z / sqrt(1 + ||z||² / 0.81), giving x and y. F applies tanh to x + y. H applies tanh to the ordered Möbius sum below. Set a = x·y, b = ||x||² and d = ||y||²."
    )
    box("M(x,y) = [(1 + 2a + d)x + (1 - b)y] / [1 + 2a + bd]")
    para(
        "H uses curvature −1 for this operation. E and F are flat controls. F is the zero-curvature limit of the composition with the same bounded inputs. All use learned leaf embeddings and one affine readout. H is a hybrid in learned coordinates. Its asymmetry and effective scale change along with its geometry. A separate arm reverses message order.",
        10.8,
    )
    end()


def comparison():
    start(3, "PRIMARY TEST", "2    The curvature comparison")
    para(
        "The primary score averages strict pair accuracy equally over three tasks and the 16/8 and 32/12 tests. The main comparison uses width four and 64 training pairs. We required at least five points of improvement with a positive lower bound against F and the validation-selected flat arm V, positive differences on at least two tasks and at most two points of shallow loss. The criteria were recorded locally before scoring."
    )
    body = []
    for h, name in [
        ("E", "E   Plain flat"),
        ("F", "F   Bounded flat"),
        ("H", "H   Möbius"),
        ("V", "V   Selected flat"),
    ]:
        body.append(
            [name]
            + [
                pct(
                    one("summary_exact", arm=h, width=4, pairs=64, task=t)["primary"], 2
                )
                for t in ("route", "extrema", "residue", "all")
            ]
            + [
                pct(
                    one("summary_fresh", arm=h, width=4, pairs=64, task="all")[
                        "primary"
                    ],
                    2,
                )
            ]
        )
    table(
        ["Student", "Route", "Extrema", "Residue", "Mean", "Repeat mean"],
        body,
        [137, 64, 75, 70, 62, 91],
        hilite=3,
    )
    caption(
        "Table 1. Percent correct on both programs. Initial columns average six draws and two starts. The last column uses 24 fresh starts with frozen learning rates on the same data. The two flat models compete on shallow validation loss separately for each fit."
    )
    body = []
    for kind in ["exact", "fresh"]:
        for ref in "FEV":
            r = one("contrast_" + kind, target="all", ref=ref, width=4, pairs=64)
            body.append(
                [("Initial" if kind == "exact" else "Repeat") + "   H − " + ref]
                + [pct(r[k], 2) for k in ("delta", "low", "high", "shallow", "seed_sd")]
            )
    table(
        ["Difference", "Deep", "95% low", "95% high", "Shallow", "Seed SD"],
        body,
        [120, 65, 80, 81, 75, 78],
        row=18,
    )
    caption(
        "Table 2. Percentage points. Seed SD is the spread of seed means across the same data draws. The first intervals average the two starts before resampling. The repeat resamples seeds as a crossed factor. The near-zero lower endpoint for repeat H − F is sensitive to Monte Carlo variation."
    )
    sub("No established advantage in data or parameters")
    para(
        "The result misses the thresholds. The repeat gain over V is 1.13 points [−2.52, 5.48]. Against V trained with four times as many pairs, initial narrow H gains 0.66 points [−4.68, 6.83]. Against width-16 V at 64 pairs, it gains 3.63 [−4.76, 11.39]. At width 16 and 256 pairs, H scores 32.57% versus 43.89% for V. Reversing H’s order reduces the primary score to 26.69%."
    )
    para(
        "In the initial comparison H scores 54.58% on individual members of 32/12 pairs and 41.33% on unconditioned 32/12 programs. F scores 45.36% and 36.24%. On shallow extrema, excluding both members if either matches a commutative training equivalent retains 242.8 pairs on average. H moves from 35.55% to 35.40%, F from 39.42% to 39.00%."
    )
    sub("What the aggregate concealed")
    para(
        "All three initial narrow models score 100% on shallow routing. At 32 leaves and depth five, F scores 0% and H 25%. At depth twelve, F recovers to 65.1% and H to 91.6%. This reversal motivated the exploratory path-length tests. Both original deep routing tests forced even paths.",
        10.9,
    )
    end()


def theorem():
    start(4, "MECHANISM", "3    A rule that hides on even paths")
    para(
        "Write s for the operator’s selection of the left or right bit. The intended rule is s(x,y). Consider the alternative 1 − s(x,y). For a leaf bit b reached by L selections, the alternative returns b for even L and 1 − b for odd L. This follows by induction from the leaf. The other branch has no effect on either deterministic rule. No number of examples restricted to even selected paths can distinguish them."
    )
    para(
        "There are 16 Boolean maps of two bits and 256 ordered pairs of such maps. We execute all 256 on each 64-pair routing draw. Exactly two fit every answer in every draw, the true rule and the complemented rule. Replacing the first pair with a three-hop pair leaves just the true rule in all six draws. Enumeration concerns this finite class only."
    )
    sub("A trained counterexample")
    para(
        "For a separate categorical model D, a leaf is a one-hot vector. Each operator has a learned distribution over outputs for each pair of input states. Softmax normalizes the K logits in every row. At each internal node the model multiplies each row by the product of its two child probabilities and sums over input states. Training uses only the root label. Binary D has 16 trainable logits. The same two tables apply at every depth."
    )
    cert = json.loads((R / "certificate.json").read_text())["cases"][0]
    table(
        ["Conditional output", "00", "01", "10", "11"],
        [
            [name] + [f"{100 * r[4]:.4f}%" for r in cert["local_rows"][i : i + 4]]
            for name, i in [("Flip left", 0), ("Flip right", 4)]
        ],
        [160, 85, 85, 85, 85],
    )
    caption(
        "Table 3. Probability of the complemented selection on every child-bit combination, training draw 0 and seed 307. The example was selected after observing failures. Probabilities come from the shared local transition tables."
    )
    sub("Proposition for the saved weights")
    para(
        "<b>Claim.</b> For every finite routing tree with a selected path of at most 150 edges, this categorical model’s top prediction in exact arithmetic equals the correct bit if and only if the selected path is even."
    )
    para(
        "<b>Proof.</b> Each of the eight rows places at least 1 − ε on the flipped selection, with ε = 0.0032. At a leaf the probability of the deterministic alternative is one. Suppose that on the selected child the alternative has mass at least 1 − kε. Conditional on that child’s alternative bit, either possible sibling bit gives the required flipped output with probability at least 1 − ε. A mixture over any sibling distribution preserves the bound. The remaining terms are nonnegative. At the parent, the mass on the alternative is therefore at least"
    )
    box("(1 - kε)(1 - ε)  ≥  1 - (k + 1)ε      and      1 - 150ε = 0.52.")
    para(
        "It exceeds one half throughout the claimed range, which fixes the top class. To certify the row bound, certificate.py reads the exact rational values of the saved binary32 logits. For every positive winning margin m it lower-bounds exp(m) by the Taylor sum through order 24 and applies the increasing map u / (1 + u). The minimum certified probability exceeds 0.99684.",
        10.7,
    )
    para(
        "A separate binary32 stress test extended 4,096 random combs to 150 hops. Every prefix followed the predicted pattern. At hop 150 the smallest observed probability on that bit was 0.7286. This numerical check samples shapes and cannot certify arbitrary floating-point executions.",
        10.5,
    )
    end()


def intervention():
    start(5, "FOLLOW-UP", "4    Separating evidence from learning")
    para(
        "At 16 leaves, we vary selected path length from 4 to 13 with 128 strict pairs and 128 unconditioned examples per maximum depth. For a fixed-shape control we generate 256 quartets. A single operator switches between leaves at depths four and five in the same 16-leaf tree of height eight. Swapping the two unequal values gives the other two programs. A quartet succeeds only when all four predictions are right."
    )
    sub("What the other students do")
    body = []
    for arm, s in [
        ("E", "E   Plain flat"),
        ("F", "F   Bounded flat"),
        ("H", "H   Möbius"),
        ("G", "G   Routing gate"),
    ]:
        r = one("route_summary", arm=arm, odd=0, checkpoint="dev")
        body.append(
            [s, "2" if arm == "G" else "90"]
            + [pct(r[k]) for k in ("even", "odd_acc", "balanced", "quartet", "blind")]
        )
    table(
        ["Student", "Params", "Even", "Odd", "All", "Quartets", "Blind"],
        body,
        [121, 65, 56, 55, 50, 82, 62],
        row=19,
    )
    caption(
        "Table 4. Percent correct. All gives equal weight to ten path lengths. Blind is individual accuracy on unconditioned trees. Each model uses 64 pairs with four-hop paths, six draws and eight starts. G learns only two scalar gates and has a strong routing prior. An even–odd gap alone does not identify a hidden rule."
    )
    para(
        "D learns the exact copy table in 41 of the first 48 fits. Four learn the flipped table, each from seed 307. Each of those four gets all 256 even-path pairs in the quartet test right and every odd-path pair wrong. Across all 48 fits, D scores 89.82% over path lengths and 85.43% on complete quartets."
    )
    sub("Does the distinguishing pair fix optimization?")
    info = []
    for stem in ("finite_extra", "finite_mixed"):
        for n in sorted(set(int(r["odd"]) for r in records(stem))):
            s = select(stem, odd=n)
            a = sum(int(r["exact_rule"]) for r in s)
            b = sum(int(r["complement"]) for r in s)
            info.append(
                [
                    str(n) + " / 64",
                    a,
                    b,
                    len(s) - a - b,
                    pct(mean(float(r["balanced_sweep"]) for r in s), 2),
                    pct(mean(float(r["quartet"]) for r in s), 2),
                ]
            )
    table(
        ["3-hop pairs", "Copy", "Flip", "Other", "All depths", "Quartets"],
        info,
        [102, 65, 62, 70, 102, 98],
        row=18,
    )
    caption(
        "Table 5. Separate categorical sweep. Each row has 24 fresh initializations × six draws. Counts compare all eight argmax transitions with each rule. Last two columns are percentages. Both training and validation use the specified fraction of three-hop paths, with eight leaves throughout."
    )
    para(
        "The 23 flipped fits at zero replacements span 11 initializations. A single replacement leaves 23, with two fits changing flip status. At 32 replacements the flipped table disappears but the number of other erroneous tables increases from six to 45. Mean depth accuracy falls by 17.63 points. Removing one shortcut is an inadequate success criterion."
    )
    para(
        "As a separate sampling test, repeating the one odd pair four times per batch moved final-step F from 57.4% to 65.1%, H from 72.1% to 73.4% and E from 61.9% to 59.6%. See boost.py for the fixed training budget and saved runs.",
        10.7,
    )
    end()


def teacher():
    start(6, "TRANSFER", "5    What transferred from Qwen4?")
    para(
        "We scored a local quantized Qwen4-35B-A3B checkpoint with a single forward pass on Python text ending in a print statement and an output comment. We restricted the next token to the legal single digits. This measures a particular forced-choice prompt. The model was given neither a chat template nor an opportunity to generate reasoning. The smaller students received parsed trees."
    )
    body = []
    for t, label in [
        ("route", "Route"),
        ("extrema", "Extrema"),
        ("residue", "Residue"),
    ]:
        a = one("teacher", task=t, split="train")
        d = one("teacher", task=t, split="far")
        body.append(
            [
                label,
                pct(a["acc"]),
                pct(a["pair"]),
                pct(d["pair"]),
                {"route": "8 / 8", "extrema": "8 / 8", "residue": "46 / 50"}[t],
                pct(d["table_pair"], 2),
            ]
        )
    table(
        ["Grammar", "Shallow item", "Shallow pair", "Deep pair", "Atoms", "Composed"],
        body,
        [81, 94, 93, 76, 68, 87],
    )
    caption(
        "Table 6. Direct teacher percentages use 512 shallow programs and 20 deep pairs per task. Atoms count all possible primitive calls. Composed evaluates their argmax table recursively on all 256 pairs at 32 leaves and depth 12. The complete primitive vocabulary and syntax are strong prior information."
    )
    para(
        "None reached the preset 80% shallow accuracy threshold. We still fit diagnostic students to soft teacher outputs on four draws. The narrow E, F and H models score 3.43%, 2.22% and 1.18% on the deep pair metric. At temperature two, supervision uses only the legal-digit distribution and a clean development set selects checkpoints. This does not support a successful whole-program transfer claim."
    )
    sub("Four mistakes become a bottleneck")
    para(
        "Both arithmetic functions are permutations in each argument when the other is held fixed. We applied this information after seeing the primary results. Independent argmax gets 46 of 50 calls right. Maximizing summed logits with a permutation constraint on rows gives 48. Requiring permutations along both axes gives 50. The resulting exact recursive interpreter solves all 256 deep pairs. Independent decoding solves 16, row constraints solve 48. This adds knowledge of the function class."
    )
    sub("A held-out test of that prior")
    para(
        "For each of 16 new grammars we generated two 5 × 5 lookup tables. Eight grammars use non-affine relabelings of addition modulo five. Eight use only row permutations. Each prompt shows a full Python tuple table to Qwen. We probe 20 entries per operator. The decoder sees only those coordinates and logits. Every deep test pair uses at least one unqueried entry under true execution."
    )
    rows = []
    for family, label in [("latin", "Both axes"), ("row", "Rows only")]:
        for mode, title in [
            ("raw", "Independent"),
            ("rows", "Rows"),
            ("latin", "Both axes"),
            ("gate", "Gated"),
        ]:
            a = select("cells", family=family, mode=mode, source="teacher")
            b = select(
                "transfer", family=family, mode=mode, source="teacher", split="far"
            )
            rows.append(
                [label, title]
                + [pct(mean(float(r[k]) for r in a)) for k in ("visible", "missing")]
                + [pct(mean(float(r["pair"]) for r in b))]
            )
    table(
        ["Family", "Constraint", "Probed", "Unqueried", "Deep pair"],
        rows,
        [107, 113, 89, 95, 95],
        row=15.5,
        size=9.6,
    )
    caption(
        "Table 7. Percentages over eight grammars per family, 128 pairs each. The stronger prior improves held-out cell recovery when valid, but even then only 15.5% of deep pairs succeed. Missing entries have tied logits. Independent decoding breaks ties toward zero."
    )
    end()


def methods():
    start(7, "REPRODUCTION", "6    Costs, uncertainty and limits")
    sub("Optimization and uncertainty")
    para(
        "For each geometry, task and width, select an Adam rate from 0.006, 0.02 and 0.06 using the first draw, seed 41, 64 pairs and shallow validation cross-entropy. Every fit runs 320 updates with gradient norm clipped at one, 16 pairs per step and matched example order. Select among steps 80, 160 and 320 by validation loss. The first test uses seeds 41 and 73. The repeat uses 1000–1023. Tuning is fixed and one initial fit reuses the tuning draw. Individual timing includes the validation passes."
    )
    para(
        "We resample the six training draws and complete test pairs within each task and shape 10,000 times, preserving model pairing. Repeat intervals also resample initialization and minibatch seeds across draws. These percentile ranges condition on the tasks, validation data and tuning. Six draws offer limited precision. Test pairs and training draws come from disjoint ordered samples. The follow-ups reuse data and are exploratory. We make no multiple-testing or task-population claim."
    )
    sub("Measured cost")
    body = []
    for arm, label in [
        ("E", "E   Plain flat"),
        ("F", "F   Bounded flat"),
        ("H", "H   Möbius"),
        ("D", "D   Categorical"),
        ("G", "G   Routing gate"),
    ]:
        r = one(
            "timings",
            task="route",
            arm=arm,
            split="far",
            width={"D": 2, "G": 1}.get(arm, 4),
        )
        body.append(
            [
                label,
                r["params"],
                f"{float(r['ms']):.3f}",
                f"{float(r['per_second']):,.0f}",
            ]
        )
    table(
        ["Routing student", "Parameters", "ms / 512 programs", "Programs / second"],
        body,
        [142, 97, 129, 131],
        row=18,
    )
    caption(
        "Table 8. Median of 21 rounds of four batched passes, one CPU thread on a Ryzen AI MAX+ 395. Ordered 32-leaf inputs, depth 12. Excludes parsing and graph assembly, with no subtree sharing. The narrow E, F and H fits averaged 0.27, 0.36 and 0.50 seconds across tasks under eight-worker training."
    )
    para(
        "At widths 4 and 16 the binary networks use 90 and 1,122 parameters. The five-value networks use 117 and 1,221. The check on Qwen involved 2,322 initial prompts (129,532 tokens, 111.5 seconds) and 640 lookup prompts (47,360 tokens, 37.7 seconds) on Radeon 8060S Vulkan, excluding load. These timings do not establish end-to-end speedups.",
        10.7,
    )
    sub("Limits and related work")
    para(
        "A supplied parse, finite output alphabet and known primitive identities substantially simplify these tasks. The categorical baseline has 250 logits on residue and achieves only 0.02% deep pairs there. The table decoder enumerates 161,280 Latin squares of order five, which restricts scale. The gate uses both axes only if its minimum visible disagreements exceed the row-only minimum by at most one. The repository includes clean and corrupted controls.",
        10.7,
    )
    para(
        "ListOps motivates controlled tree evaluation [1]. We borrow the Möbius operation from prior hyperbolic architectures [2]. The alternative rules illustrate underspecification [3]. Structured recursion has a wider literature [4]. We claim a reproducible example, with no priority claim for the general phenomena.",
        10.7,
    )
    global y
    for label, href in [
        (
            "1    Nangia and Bowman · ListOps (2018)",
            "https://aclanthology.org/N18-4013/",
        ),
        (
            "2    Ganea, Bécigneul and Hofmann · Hyperbolic Neural Networks (2018)",
            "https://arxiv.org/abs/1805.09112",
        ),
        (
            "3    D’Amour et al. · Underspecification Presents Challenges for Credibility in Modern Machine Learning (2022)",
            "https://jmlr.org/papers/v23/20-1335.html",
        ),
        (
            "4    Neural-Symbolic Recursive Machine for Systematic Generalization (2022)",
            "https://arxiv.org/abs/2210.01603",
        ),
    ]:
        link(L, y + 9, label, href, 8.7)
        y += 14
    end()


for page_fn in (first, design, comparison, theorem, intervention, teacher, methods):
    page_fn()
c.save()
