"""Generate the working paper from the saved measurements using ReportLab."""

import csv
import os
import sys
from pathlib import Path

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
url = "https://unixsysdev.github.io/helm/forecast/"
repo = "https://github.com/unixsysdev/helm/tree/failure-forecast/experiments/forecast"
c = canvas.Canvas(
    sys.argv[1] if len(sys.argv) > 1 else "Failure-Forecast.pdf",
    pagesize=A4,
    invariant=1,
)
c.setTitle("Failure Forecast, revision 1 | Curvature Lab, Sinorom")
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
        (x, H - y - 3, x + fm.stringWidth(label, "Bold", sz) + 1, H - y + sz + 2),
        relative=0,
        thickness=0,
    )


def start(n, tag, title):
    global y, page
    page = n
    link(L, 39, "CURVATURE LAB    /    sinorom.ro", "https://sinorom.ro/", 9)
    txt(B, 39, "HELM     /     03      ·      " + tag, 8.5, "Mono", muted, "right")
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
    txt(B, 815, f"{page:02d}   /   08", 8.5, "Mono", muted, "right")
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
            leading=(1.31) * size,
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


names = dict(
    record="Direct lookup",
    copy="Variable copy",
    choice="Conditional",
    sum="Arithmetic",
    position="Circular position",
    symbols="Symbol lookup",
    extrema="Min / max",
)
tasks = list(names)
qualified = ["copy", "choice", "sum", "position", "extrema"]
first_hash = "31251436e34adb3f3124d8a5415b6d1d54b290ca"
second_hash = "6e323241cd6a6cf3c39d9c3b7e316471d488fd13"


def commit(rev):
    return "https://github.com/unixsysdev/helm/tree/" + rev + "/experiments/forecast"


def band(r, lower="lo", upper="hi", places=1):
    return "[" + pct(r[lower], places) + ", " + pct(r[upper], places) + "]"


def abstract():
    global y
    start(1, "PROSPECTIVE TEST", "")
    txt(L, 114, "Failure Forecast", 43, "Strong")
    txt(
        L, 146, "Can a program reveal which question a model will miss?", 17, "UI", teal
    )
    txt(
        L,
        175,
        "Curvature Lab, a Sinorom project     ·     Working paper     ·     Synthetic program execution",
        10,
        "UI",
        muted,
    )
    y = 198
    para(
        "<b>Abstract.</b> We published predictions of errors before running three Qwen checkpoints on longer Python programs. Each program supports two queries differing only in the printed variable. Among 720 eligible programs for the largest checkpoint, 429 yielded exactly one error. A predictor using the source dependency path identified 360 of these errors (83.9%). It beat our prespecified length, recency and text controls. A simple rule added after scoring, choosing the longer path, reached 83.2%."
    )
    para(
        "A second prospective test held the number of assignments fixed and reduced the gap between path lengths. The predictor scored 67.2% against 67.0% for the depth rule. With equal active depths it scored 55.3% [47.3, 63.5]. Evidence for individual failure prediction beyond depth remains weak."
    )
    y += 2
    rect(L, y, D, 168, ink)
    txt(
        L + 15,
        y + 20,
        "WHICH QUERY FAILS?     /     PAIRS WITH ONE WRONG ANSWER",
        9,
        "Mono",
        "#d9e7ef",
    )
    for i, (tag, g, label) in enumerate(
        [
            ("main", "all", "Initial test"),
            ("stress", "all", "Fresh test"),
            ("stress", "equal", "Equal depth, fresh"),
        ]
    ):
        r = one("challenge", study=tag, group=g)
        y0 = y + 39 + i * 34
        txt(L + 15, y0 + 10, label, 10, "UI", "#ffffff")
        txt(L + 15, y0 + 22, r["discordant"] + " pairs", 8, "Mono", "#bccedd")
        for q, (k, col) in enumerate([("rank", "#75ddff"), ("depth", "#ffb36b")]):
            a = float(r[k])
            rect(L + 146, y0 + q * 12, 285, 8, "#283e54")
            rect(L + 146, y0 + q * 12, 285 * a, 8, col)
            txt(B - 14, y0 + 7 + q * 12, pct(a) + "%", 8.7, "Mono", col, "right")
    txt(
        L + 15,
        y + 154,
        "Blue = learned forecast      /      Amber = longer path      /      Scale 0–100%",
        9,
        "UI",
        "#dfecf3",
    )
    y += 179
    caption(
        "Figure 1. Both questions use the same assignments. The forecast receives no test answer, target logits or hidden activations. A tied ranking earns half. The first and second tests have different mixtures of active lengths."
    )
    sub("A stronger result from changing the input")
    para(
        "Keeping only the assignments required for the printed variable raised Qwen4 accuracy from 58.5% to 71.8% on 1,440 individual questions. It fixed 281 answers and broke 90. Variable copying contributed 129 of the 191 net corrections. This transformation uses the known structure of simple, side-effect-free programs."
    )
    para(
        "<b>Scope.</b> These tests rank digits 0–3 at a fixed completion position. A separate attention intervention is confined to the smaller model. We do not establish a general error detector, a universal neural mechanism or a hyperbolic advantage.",
        10.7,
    )
    sub("Where this fits")
    para(
        "Predicting model success has precedents in self-assessment and hidden-state probes (Kadavath et al., 2022 and Lugoloobi et al., 2026). Our narrower question is how much a source-only predictor adds over a dependency count on matched inputs. Pages 3–4 show the two time-ordered tests. Pages 5–7 separate input edits, head interventions and readouts.",
        10.7,
    )
    end()


def setup():
    global y
    start(2, "DESIGN", "1    Two questions about one program")
    para(
        "Each body interleaves two calculation chains. Two registers start at single digits. At each round each chain assigns a new name, in randomized order. For each of the two final variables we append a separate print statement and a comment requesting its output. The reference interpreter executes the generated grammar and checks the answers against CPython. Distinct answers are required. The body is identical within a pair."
    )
    rect(L, y, D, 116, pale)
    for i, s in enumerate(
        [
            "p=3    c=2",
            "d=c−1  g=p−1",
            "b=d−1  y=g−1",
            "e=b+1  r=y−1",
            "j=r+1  w=e+1",
            "s=w+1  k=p−1",
        ]
    ):
        txt(L + 16, y + 18 + i * 16, s, 10.6, "Mono", ink)
    for i, (s, col) in enumerate(
        [
            ("print(s)    5 active steps", teal),
            ("Python 3    Qwen4 1    Risk 67.9%", ink),
            ("print(k)    1 active step", teal),
            ("Python 2    Qwen4 2    Risk 4.8%", ink),
        ]
    ):
        txt(L + 195, y + 23 + i * 23, s, 10.3, "Mono", col)
    y += 127
    caption(
        "Example 51. Shown two assignments per row for readability. Each assignment is a separate line in the model prompt. Both queries contain all twelve assignments. The forecast estimates the risk of a wrong digit."
    )
    sub("Families and an independent screen")
    rows = []
    for t in tasks:
        rows.append(
            [names[t]]
            + [pct(one("gate", task=t, model=m)["acc"]) for m in ["q3", "q35", "q4"]]
        )
    table(
        ["Task", "Qwen3 0.6B", "Qwen3.5 0.8B", "Qwen4 35B A3B"],
        rows,
        [162, 99, 111, 125],
        row=18,
    )
    caption(
        "Table 1. Percent correct among 96 one-update questions per cell. Eligibility required 80% individual accuracy. Direct lookup assigns a new literal at every step. This positive control was excluded from the reasoning forecast."
    )
    para(
        "The six other families use aliases, constant Python conditionals, addition or subtraction of one, movement around a four-position ring, tuple indexing by a symbol, or successive minima and maxima. Operands, identifiers and assignment order vary. Qwen4 was the only checkpoint that passed at least two reasoning families. Five qualified. Qwen3 passed copying only. Qwen3.5 qualified for no reasoning task."
    )
    para(
        "Calibration used 72 fresh pairs per family at each of one, two and three rounds. The main test used 72 pairs per family at each of five and seven rounds. Half of the test pairs inserted spaces around assignment signs. Within each family, layout, length and dependency condition, all 12 ordered unequal answer pairs occur equally often. All program bodies are distinct after removing spaces.",
        10.8,
    )
    para(
        "This generator targets a narrower setting than general code execution benchmarks such as CRUXEval (Gu et al., 2024). Comparing the checkpoints also changes size, architecture, inference stack and quantization. It is not a controlled scaling experiment.",
        10.7,
    )
    end()


def forecast():
    start(3, "PRIMARY OUTCOME", "2    Before and after a model call")
    para(
        "For each checkpoint, we fit logistic regressions on shallow and intermediate failures for all six reasoning families. Inputs use family metadata and observable code. L uses length and round count. R adds whether the queried name was assigned last. T adds character 2–4-gram TF-IDF to R. P adds static dependency-path features to R. It follows references back to their start, counting active steps, spans, gaps and irrelevant lines. It never evaluates the arithmetic. We standardized the training features, clipped at three standard deviations and used C = 0.04."
    )
    para(
        "We also fitted P while withholding each scored family in turn. Separately, C calibrates one minus the largest restricted softmax probability with shallow labels. C needs the target model’s answer logits. The first five methods can be applied before calling the target model. These learned forecasters require calibration examples with known outcomes from that checkpoint."
    )
    body = []
    for key, label in [
        ("L", "Length"),
        ("R", "Recency"),
        ("T", "Text + recency"),
        ("P", "Path forecast"),
        ("transfer", "Leave family out"),
        ("C", "Model confidence"),
    ]:
        r = one("contrasts", model="q4", arm=key)
        s = one("scores", model="q4", group="primary", method=key)
        body.append(
            [
                label,
                pct(r["rank"]),
                band(r, "rank_lo", "rank_hi"),
                f"{float(s['auc']):.3f}",
                f"{float(s['brier']):.3f}",
                pct(s["mean_risk"]),
            ]
        )
    table(
        ["Method", "Rank %", "95% interval", "AUROC", "Brier", "Risk %"],
        body,
        [142, 62, 96, 66, 61, 72],
        row=19,
        hilite=4,
    )
    caption(
        "Table 2. Qwen4. Rank applies to 429 split decisions. The last three columns use all 1,440 questions. Risk is the mean forecast failure probability. Observed failure was 41.5%. Brier loss is the mean squared error in predicted probability, lower is better. AUROC measures discrimination across individual questions."
    )
    sub("Which claims passed?")
    para(
        "Qwen4 got both answers right on 207 programs, both wrong on 84, and one wrong on 429. The local plan required at least 100 split decisions, rank accuracy of at least 55%, and a gain of at least three percentage points with a positive lower bound over each of L, R and T. P gained 33.9 points [30.9, 36.9], 32.9 [27.2, 38.6] and 36.6 [31.1, 42.0], respectively. Brier loss was also lower against all three controls."
    )
    para(
        "The separate test against confidence failed. P trailed by 3.0 points [−6.6, 0.7] on ranking, although its Brier loss was lower by 0.032 [0.023, 0.041]. The smaller replication was weak. On Qwen3 copying, P ranked 61 of 100 split decisions correctly, compared with 59 for R and 61 for C. The gain over R was 2 points [−10.8, 14.6]."
    )
    para(
        "On Qwen4, 296 of 307 split decisions with unequal depths were called correctly. With equal depths the figure was 64 of 122. The difference motivated a second prospective test.",
        10.8,
    )
    sub("How dependent was the score on surface form?")
    para(
        "Compact prompts produced 217 split decisions and 85.97% ranking accuracy. Spaced prompts produced 212 and 81.73%. These are disjoint samples, so this is a descriptive comparison. Rank varied from 57.1% for extrema to 92.0% for circular position. The script forecasts all tasks. Only the screened families support the claimed comparison.",
        10.7,
    )
    end()


def stress():
    start(4, "FALSIFICATION", "3    How much can depth explain?")
    para(
        "The initial test intentionally paired a full dependency chain with a one-step chain in two thirds of programs. The other third used two full chains. A post-hoc rule simply chooses the longer chain, splitting ties. It earns 83.2%. P gains only 0.70 points [−1.71, 3.16] over that rule. A strong overall score can therefore coexist with poor discrimination at equal depth."
    )
    sub("A harder prediction file")
    para(
        "After observing the initial scores we published 1,560 new predictions for 780 fresh bodies. All have seven rounds and compact syntax. The same fitted path predictor sees only the code and task. To make a path of length a, the assignment at round 8−a refers back to the initial register. The subsequent steps continue normally. For any length above one, the final update uses its own previous round. We balance ordered answer pairs and which lane is written last within each length comparison."
    )
    body = []
    for key in [
        "1-7",
        "2-3",
        "3-5",
        "5-7",
        "1-1",
        "2-2",
        "3-3",
        "5-5",
        "7-7",
        "equal",
        "all",
    ]:
        r = one("challenge", study="stress", group=key)
        body.append(
            [
                {"all": "All pairs", "equal": "All equal"}.get(
                    key, key.replace("-", " vs ")
                ),
                r["n"],
                r["discordant"],
                pct(r["rank"]),
                band(r, "low", "high"),
                pct(r["depth"]),
                pct(r["conf"]),
            ]
        )
    table(
        ["Steps", "Bodies", "Splits", "Path %", "95% interval", "Depth %", "Conf. %"],
        body,
        [85, 61, 55, 61, 102, 67, 65],
        row=17.6,
        size=9.6,
        hilite=10,
    )
    caption(
        "Table 3. Ranking the failing question among split decisions. All equal pools the five equal-depth rows. Depth splits ties. Confidence uses the final four-digit softmax. Short rows have substantial uncertainty. Intervals describe these synthetic strata."
    )
    para(
        "Across the fresh test, P ranks 275 of 409 split decisions correctly. Its gain over the depth rule is 0.24 points [−3.28, 3.76]. The key equal-depth check is 73 of 132, or 55.3% [47.3, 63.5]. A two-sided binomial reference conditional on independent, exchangeable orientations gives p = 0.258. Exchangeability is an assumption of that reference model."
    )
    para(
        "Even among unequal pairs where both chains exceed one step, P scores 63.9%, compared with 67.0% for the longer-path rule. These results support an association with dependency length. They leave little evidence for reliable ranking beyond that feature.",
        10.8,
    )
    para(
        "The 1-versus-7 comparison drives much of the apparent ease of the original-style contrast. The design isolates total written length within each pair. The number of active steps remains linked to distracting updates and distance to the initial register. The study cannot identify an intrinsic computational limit from those features alone.",
        10.7,
    )
    end()


def repair():
    start(5, "INPUT INTERVENTION", "4    Which lines does an answer need?")
    para(
        "For each output we traverse the single-assignment program backwards. Trimming retains precisely the ancestors of the queried variable, in order. Reordering places irrelevant assignments first and active ones last, moving shared ancestors ahead of both if needed. No answer is inserted. Python verified the reference digit of all 4,032 rewritten questions. This transformation assumes pure expressions with no exceptions or side effects."
    )
    body = []
    for t in qualified + ["primary"]:
        a = one("rewrite_summary", tag="q4", mode="slice", group=t)
        b = one("rewrite_summary", tag="q4", mode="order", group=t)
        body.append(
            [
                names.get(t, "All five"),
                pct(a["before"]),
                pct(b["after"]),
                pct(a["after"]),
                a["corrected"],
                a["harmed"],
                band(a),
            ]
        )
    table(
        ["Family", "Original", "Order", "Trim", "Fixed", "Hurt", "95% trim gain"],
        body,
        [110, 65, 56, 52, 55, 49, 111],
        row=19,
        size=9.7,
        hilite=6,
    )
    caption(
        "Table 4. Qwen4 item accuracy (%) on 288 questions per family, 1,440 in total. The last columns count incorrect-to-correct and correct-to-incorrect changes after trimming. Intervals are percentage points relative to the original. This is a paired analysis of all questions, without conditioning on a split decision."
    )
    para(
        "Trimming moved 843 correct answers to 1,034. Copying accounts for 129 of the 191 net corrections. Outside copying the gain is 62 of 1,152, or 5.38 points. The benefit varies by task. In circular position updates, 27 fixes were nearly offset by 24 regressions. The main set fell from 140,256 input tokens to 59,808. Reordering retained the exact token count of each prompt and raised accuracy by 2.92 points [0.83, 4.93]."
    )
    sub("Could recency explain the ordering effect?")
    para(
        "A post-hoc control swaps only the final two independent assignments when the requested variable is written second to last. The other 720 prompts stay untouched. This lifted overall accuracy to 59.38%, a gain of 0.83 points [−0.42, 2.08]. The broader ordering intervention gained 6.11 points where the target originally appeared earlier and lost 0.28 where it was already last. These are exploratory subgroups."
    )
    sub("Allocating a fixed number of rewrites")
    para(
        "If only half the questions can be trimmed, choosing the 720 highest P risks yields 69.58% overall accuracy. The expected result of uniform selection is 65.17%. The conditional lift is 4.41 points [3.33, 5.45]. Selecting by recency risk gives 67.08%, and ranking by depth with random tie resolution gives 68.06%. Leave-family-out scoring gives 70.83%. Always trimming reached 71.81%."
    )
    para(
        "The budget is hypothetical. These are offline policy estimates using both observed outcomes for each question. We hold policy assignments fixed in resampling. A budget measured in tokens, latency or money would be different. A failure forecast alone cannot tell us whether a particular rewrite will help.",
        10.7,
    )
    caption(
        "Depth-only allocation gives 68.06% by treating longer paths first and averaging over ties. P gains 1.53 points [0.52, 2.50] on this specific post-hoc comparison. Gains do not persist for every intervention. With reordering the P policy scores 60.83% compared with 60.00% for uniform allocation."
    )
    end()


def intervention():
    global y
    start(6, "ATTENTION", "5    A small-model intervention")
    para(
        "On Qwen3 0.6B, the only eligible reasoning family was copying. The baseline got 152 of 288 deep answers correct. Trimming reached 273 of 288 (94.8%), correcting 124 and harming three. Reordering reached 229 of 288 (79.5%). We separately asked whether the model uses a small set of final-position head outputs to distinguish two queries over the same prefix."
    )
    sub("Selection on shallow programs only")
    para(
        "At each of 448 attention heads, compute the gradient of the own-digit minus other-digit logit margin with respect to the head output before its output projection. Dot it with the original minus paired head activation and average across the 432 shallow copying questions. Choose the top four scores. For each, use another head in the same layer with the closest mean activation norm, without replacement. Layer and head indices start at zero."
    )
    a = [r for r in records("heads") if r["role"] == "target"]
    table(
        ["Layer", "Head", "Attribution", "Mean norm", "Matched head"],
        [
            [
                r["layer"],
                r["head"],
                f"{float(r['attribution']):.3f}",
                f"{float(r['norm']):.2f}",
                s,
            ]
            for r, s in zip(a, [9, 13, 3, 6])
        ],
        [72, 70, 119, 111, 125],
        row=17,
    )
    caption(
        "Table 5. Linearized effect estimates on calibration inputs. Selected heads do not see evaluation outcomes during ranking. The matched set controls activation scale and layer only."
    )
    sub("Replace signals, then rerun the model")
    para(
        "For every program we cached the original head vectors at the final prompt position in both directions. Each target receives the paired question’s cached vector at the selected sites, with later computations recomputed. Half swap uses a 50% blend. All changes below refer to a fresh, same-batch baseline. One of 288 baseline top choices differed from the main capture, with a maximum per-digit difference of 0.125 logits."
    )
    rows = []
    for stem, title in [("patch_summary", "First"), ("patch_repeat_summary", "Fresh")]:
        q = {r.get("condition", r.get("arm")): r for r in records(stem)}
        diff = q["swap-control"]
        rows.append(
            [title]
            + [pct(q[k]["acc"]) for k in ["baseline", "half", "swap", "control"]]
            + [
                f"{float(diff['move']):.3f}",
                f"[{float(diff['lo']):.3f}, {float(diff['hi']):.3f}]",
            ]
        )
    table(
        ["Set", "Base", "Half", "Full", "Control", "Shift", "95% interval"],
        rows,
        [63, 55, 54, 55, 76, 68, 124],
        row=18,
    )
    caption(
        "Table 6. Accuracy (%) and shift toward the other question’s digit in logit-margin units, selected swap minus control. Program-level resampling keeps both directions together. First includes 144 five- or seven-round programs, fresh includes all 156 copying programs from the second forecast."
    )
    para(
        "The signed shift replicates at a substantially smaller magnitude. In a separate fresh-set check, moving away from the alternative signal increased accuracy by 1.28 points [−2.56, 5.13]. This does not support a reliable repair. The intervention shows local influence at these sites. It cannot identify a complete circuit or explain the Qwen4 forecast.",
        10.7,
    )
    para(
        "The donor’s digit becomes more likely on average, which is an effect on an output contrast. Neither a changed score nor a gradient identifies the semantic content of a head by itself. Different patch positions, metrics or corruption choices could change these findings (Zhang and Nanda, 2023).",
        10.7,
    )
    end()


def geometry():
    start(7, "REPRESENTATION", "6    Reading the frozen hidden states")
    para(
        "The HELM project asks whether geometry can improve knowledge transfer. We restricted the state-probe analysis to Qwen3 copying, where we have access to the full model. We extracted the final prompt position after blocks 4, 8, 12, 16, 20, 24 and 28. The last state includes final normalization. Neither answer selection nor failure forecasting here avoids the cost of the forward pass."
    )
    sub("Equal-capacity geometry comparison")
    para(
        "We L2-normalize states, reduce to 64 principal components and scale by a shared root mean square. All transforms fit on training vectors. A linear readout provides a reference. Both geometric readouts project to eight dimensions and learn one prototype per class. Map projections and prototypes by b(z) = 0.9z / sqrt(1 + ||z||²). The logit is a class bias minus four times the squared distance."
    )
    box("Flat    D = ||u - v||²              Curved    D = acosh(1 + 2Dflat / A)² / 4")
    caption(
        "Here u and v are the mapped vectors and A = (1 − ||u||²)(1 − ||v||²). The curved expression is the squared Poincaré distance divided by four for comparable local scale. The implementation floors the interior increment at 0.000001."
    )
    para(
        "For each target and arm, select the block of minimum mean cross-entropy over two seeds on three-round examples after fitting on one and two rounds. Refit on all 432 calibration examples with 12 seeds, 100 full-batch AdamW steps, rate 0.01 and gradient norm clipping at one. Use the same programs, step counts and layer candidates for each readout."
    )
    rows = []
    for r in records("probe_summary"):
        rows.append(
            [
                r["target"].capitalize(),
                r["arm"].capitalize(),
                r["block"],
                r["parameters"],
                pct(r["acc"]),
                pct(r["acc_sd"]),
                pct(r["rank"]) if r["rank"] else "—",
            ]
        )
    table(
        ["Target", "Probe", "Block", "Params", "Acc. %", "SD", "Rank %"],
        rows,
        [83, 81, 62, 70, 72, 53, 75],
        row=18.3,
    )
    caption(
        "Table 7. Mean item accuracy and standard deviation across initializations on 288 deep copying questions. Error probes predict whether the frozen checkpoint will miss the question. Rank is evaluated on 100 split decisions. Variation across seeds does not measure uncertainty across models or families."
    )
    para(
        "We also froze the layer for both geometries. At block 16, the curved error probe ranked 58.7% correctly against 55.8% for flat. At block 28, the order reversed (54.3% versus 58.1%). For digit prediction at block 28, the flat probe reached 47.3% versus 46.4% for curved. With shallow layer selection, the best digit probe remained below the original model’s 52.8%."
    )
    para(
        "These readouts show no consistent geometric benefit. Only one checkpoint and one family qualified for this analysis. The probes rely on hidden states and cannot be deployed independently as small substitute reasoning models.",
        10.6,
    )
    caption(
        "Following the geometry of the Poincaré ball discussed by Ganea et al. (2018), the metric comparison constrains both inputs to radius below 0.9. Curvature affects the score function. This analysis does not move the transformer itself into a different space."
    )
    end()


def limits():
    global y
    start(8, "AUDIT", "7    Reproduction and limits")
    para(
        "Two public Git checkpoints preserve the predictions and code. We balanced synthetic inputs with a reference interpreter and withheld deep model outcomes from both forecasting steps. The first file contains five methods for each of three checkpoints. The second uses the same Qwen4 P fit. Both can be recomputed without the target model from saved calibration logits. The design record and commit order support an audit. They do not constitute independent preregistration or peer review."
    )
    link(
        L,
        y + 9,
        "First predictions     /     3125143     /     2,016 questions per checkpoint",
        commit(first_hash),
        9.2,
    )
    y += 18
    link(
        L,
        y + 9,
        "Depth challenge     /     6e32324     /     1,560 new Qwen4 questions",
        commit(second_hash),
        9.2,
    )
    y += 23
    sub("Model and inference record")
    para(
        "The checkpoints are Qwen3 0.6B in bfloat16 via Transformers 4.52.3 on a Ryzen AI MAX+ 395, Qwen3.5 0.8B Q8 and Qwen4 35B A3B mixed GGUF via llama.cpp and Radeon 8060S Vulkan. Names refer to local metadata. We provide checksums and restricted logits. Model weights are not redistributed. The two GGUF captures used batches of ten and eight, respectively, and separate sequence contexts. Qwen3 used batches of 24. We read the final real prompt position before right padding."
    )
    para(
        "The first Qwen4 deep run processed 212,256 tokens in 209 seconds. The 4,032 rewrites took 293 seconds for 296,112 tokens. The challenge took 130 seconds for 160,368 tokens. These exclude loading. The prompt ends with a Python print statement and an output comment. No chat template, chain of thought, tool call or generated explanation is evaluated."
    )
    sub("Sensitivity to batching")
    rows = records("batch_sensitivity")
    table(
        ["Qwen4 subset", "Correct / 240", "Same as main", "Splits", "Path rank %"],
        [
            [name, r["correct"], r["same_main"], r["splits"], pct(r["rank"])]
            for name, r in zip(
                [
                    "Original, batch 8",
                    "Subset, batch 4",
                    "Same order, 4",
                    "Same subset, batch 8",
                ],
                rows,
            )
        ],
        [149, 92, 102, 65, 88],
        row=17,
    )
    caption(
        "Table 8. Two bodies per eligible task, height, layout and jump cell, sampled without using outcomes. On the first batch-four run, 234 of 240 unrestricted top tokens were legal digits. Individual predictions can change across executions. Compared with the original capture, 17 choices changed in the smaller batches. Repeating the identical small batches reproduced every stored digit logit. Small intervention effects warrant caution."
    )
    para(
        "Intervals are percentiles of 10,000 paired resamples of whole programs within task and design strata, with each model and calibrated predictor fixed. We do not adjust exploratory comparisons for multiplicity or infer performance on natural programs, free-form reasoning, other weights or unseen environments.",
        10.6,
    )
    sub("Related work")
    refs = [
        (
            "Kadavath et al. (2022). Language Models (Mostly) Know What They Know.",
            "https://arxiv.org/abs/2207.05221",
        ),
        (
            "Gu et al. (2024). CRUXEval. Code reasoning, understanding and execution.",
            "https://arxiv.org/abs/2401.03065",
        ),
        (
            "Lugoloobi et al. (2026). LLMs Encode Their Failures. Pre-generation activation probes.",
            "https://arxiv.org/abs/2602.09924",
        ),
        (
            "Zhang and Nanda (2023). Towards Best Practices of Activation Patching in Language Models.",
            "https://arxiv.org/abs/2309.16042",
        ),
        (
            "Ganea, Bécigneul and Hofmann (2018). Hyperbolic Neural Networks.",
            "https://arxiv.org/abs/1805.09112",
        ),
    ]
    for text, href in refs:
        link(L, y + 8, text, href, 8.9)
        y += 13
    end()


for f in (abstract, setup, forecast, stress, repair, intervention, geometry, limits):
    f()
c.save()
