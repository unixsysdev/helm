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
url = "https://unixsysdev.github.io/helm/competition/"
repo = "https://github.com/unixsysdev/helm/tree/competing-computations/experiments/competition"
c = canvas.Canvas(
    sys.argv[1] if len(sys.argv) > 1 else "Competing-Computations.pdf",
    pagesize=A4,
    invariant=1,
)
c.setTitle("Competing Computations, revision 1 | Curvature Lab, Sinorom")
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
    txt(B, 39, "HELM     /     04      ·      " + tag, 8.5, "Mono", muted, "right")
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


def summary(a, k, tag="q4", group="copy"):
    return one("summary", model=tag, analysis=a, metric=k, group=group)


def avg(a, k, tag="q4", group="copy"):
    return pct(summary(a, k, tag, group)["mean"], 2)


def band(r, scale=100, places=2):
    v = [float(r[k]) * scale for k in ("mean", "lo", "hi")]
    return f"{v[0]:+.{places}f}  [{v[1]:.{places}f}, {v[2]:.{places}f}]"


def citation(t, u):
    global y
    link(L, y + 9, t, u, 9)
    y += 18


def rule(x1, y1, x2, y2, col, w=1):
    c.setLineWidth(w)
    c.setStrokeColor(C(col))
    c.line(x1, H - y1, x2, H - y2)


def cover():
    global y
    start(1, "PAIRED EXPERIMENT", "")
    txt(L, 109, "Competing Computations", 39, "Strong")
    txt(L, 143, "When an irrelevant name changes a model’s answer", 17, "UI", teal)
    txt(
        L,
        170,
        "Curvature Lab, a Sinorom project     ·     Working paper     ·     Synthetic program execution",
        10,
        "UI",
        muted,
    )
    y = 194
    para(
        "<b>Abstract.</b> A language model tracing a variable can select the output of a different calculation. We asked whether changing only the references in an irrelevant chain would redirect errors toward that chain. We generated three interleaved chains with distinct starting digits and kept the queried computation fixed. We recorded the design and decision rule before collecting model answers."
    )
    para(
        "On 576 Qwen4 target queries paired within 144 layouts, the one-step rival supplied 378 answers and the other rival supplied 104, a difference of 47.57 percentage points [41.32, 53.65]. Accuracy on the requested digit fell from 29.17% to 16.15%. An unused shortcut with the same token counts retained a 39.41-point preference. A comment naming a rival’s starting variable produced a 37.33-point preference. A separate test with 144 new programs reproduced this comment effect at 36.11 points [29.17, 43.40]. Qwen3 showed little shortcut preference on copying."
    )
    rect(L, y, D, 170, ink)
    txt(
        L + 15,
        y + 20,
        "ONE PROGRAM     /     THREE ANSWERS TO print(e)",
        9,
        "Mono",
        "#dde7ec",
    )
    for i, (tag, nodes, val, col) in enumerate(
        [
            ("Target", "tkcape", 3, "#68edd9"),
            ("Rival X", "gbfuhy", 2, "#ff9b72"),
            ("Rival Y", "rqmzwd", 1, "#b6a2ff"),
        ]
    ):
        py = y + 52 + 34 * i
        txt(L + 15, py + 3, tag, 10, "Bold", col)
        txt(L + 86, py + 3, str(val), 11, "Mono", col)
        for j, q in enumerate(nodes):
            xx = L + 117 + j * 41
            if j:
                rule(xx - 31, py, xx - 10, py, "#647887", 0.7)
            txt(xx, py + 3, q, 10, "Mono", col, "center")
        if i:
            c.setStrokeColor(C(col))
            c.setLineWidth(0.9)
            c.bezier(
                L + 117,
                H - py + 6,
                L + 130,
                H - py + 22,
                L + 309,
                H - py + 22,
                L + 322,
                H - py + 6,
            )
        txt(
            B - 16,
            py + 3,
            ["Original → 3", "y = g → 2", "d = r → 1"][i],
            10,
            "Mono",
            col,
            "right",
        )
    txt(
        L + 15,
        y + 153,
        "Python always prints 3. Each rival shortcut is applied separately.",
        9,
        "UI",
        "#dbe6ef",
    )
    y += 181
    caption(
        "Figure 1. Selected replay 004, grouped into chains for clarity. Each name carries its row’s digit. Starting from the unchanged body, replace only y=h with y=g or only d=w with d=r. The right column reports actual model choices."
    )
    sub("Interpretation")
    para(
        "A late reference can redirect the output even without changing the requested computation. The matched controls also show why a simple preference for low dependency depth is insufficient. The results identify sensitivity to the prompt. They leave the internal cause open."
    )
    para(
        "<b>Scope.</b> The readout ranks four digits at one output position on two local checkpoints. Score centering across three queries helps when answers differ and fails when they agree. No model was retrained.",
        10.7,
    )
    citation("Explore the program, controls and saved answers", url)
    end()


def design():
    global y
    start(2, "DESIGN", "1    Change the rival, hold the query fixed")
    para(
        "In a retrospective audit of Failure Forecast, Qwen4 chose the same digit for both questions on 80 of 96 unequal-depth copying programs. In 77 of those 80, it chose the shorter path’s digit. Two distinct inputs make this close to a binary choice. We designed a new test with three distinct digits, two competitors and a fourth possible output that appears nowhere in the copy program."
    )
    sub("Experimental unit")
    para(
        "Each layout interleaves three chains of six assignments. A chain begins with a digit and then copies a variable five times. T is the requested chain. X and Y are irrelevant to its value. These labels are analytical roles and never appear as instructions in the prompt. Python names are sampled without replacement. Only the final print statement names the requested endpoint."
    )
    para(
        "We crossed all 24 ordered triples of distinct digits from 0 to 3 with all six final assignment orders. The 144 layouts have independently randomized intermediate schedules and balanced initial orders. A mirror exchanges X and Y digits without moving any lines. These 288 bodies yield 576 target prompts under the two direct shortcuts. We hold fixed the spelling, position and value of every target assignment."
    )
    sub("Paired changes to one rival")
    table(
        ["Condition", "Update 4", "Update 5", "End depth", "Additional change"],
        [
            ["Baseline", "h=u", "y=h", "5", "None"],
            ["One step", "h=u", "y=g", "1", "None"],
            ["Unused", "h=g", "y=u", "4", "None"],
            ["Two steps", "h=g", "y=h", "2", "None"],
            ["Comment", "h=u", "y=h", "5", "Add # g before print"],
            ["Trim", "—", "—", "—", "Keep only T"],
        ],
        [103, 75, 75, 75, 165],
        row=20,
        hilite=2,
    )
    caption(
        "Table 1. Rival X of replay 004. The initial name g and its third successor u both hold 2. In the unused condition the shortcut ends at h and y bypasses h. These lead to identical Python values in every assignment retained. Repeat each intervention separately on Y."
    )
    sub("Fourteen prompts per body")
    para(
        "The ten T queries cover the baseline, the two rival choices for each of four interventions and the target slice. For the two one-step bodies we add queries about X and Y. Each prompt ends in a print statement and a Python output comment. No chat template is used. No answer, chain labels or model rationale is appended."
    )
    para(
        "The reflection challenge uses 72 new mirrored layouts. Each final assignment computes 3 minus its input. We reverse the initial digits so that the requested final outputs stay balanced. Another 48 unmirrored copy layouts assign the same digit to all three roots. Only correctness is interpretable on that control. Across the three sets we checked 6,720 prompts in Python before inference."
    )
    end()


def primary():
    global y
    start(3, "PRIMARY OUTCOME", "2    Which digit wins?")
    para(
        "On a query about T, score +1 if the chosen digit belongs to the rival with the shortcut, −1 if it belongs to the other rival and zero otherwise. Average the two rival assignments and both mirrors within a layout. A model always returning one fixed digit for the two prompts scores zero on that pair, even when both answers are wrong."
    )
    box("Preference = P(shortcut rival chosen) − P(other rival chosen)")
    sub("Primary Qwen4 test on copying")
    data = [
        ("Target", 93, teal),
        ("Shortcut rival", 378, hot),
        ("Other rival", 104, "#685393"),
        ("Fourth digit", 1, muted),
    ]
    for i, (label, count, color) in enumerate(data):
        yy = y + 9 + 23 * i
        txt(L, yy + 4, label, 10, "Bold", color)
        rect(L + 106, yy - 5, 277, 10, "#e7edf1")
        rect(L + 106, yy - 5, 277 * count / 576, 10, color)
        txt(B, yy + 3, f"{count}  /  {pct(count / 576)}%", 10, "Mono", color, "right")
    y += 103
    caption(
        "Figure 2. Top choice among digits 0–3 on 576 target queries, with bar lengths on a 0–100% scale. The full vocabulary winner was a legal digit in every Qwen4 main-battery call. Counts are descriptive. Resampling uses layouts."
    )
    para(
        "The 274-choice difference gives +47.57 points [41.32, 53.65]. The prespecified criterion required at least ten points and a positive lower bound. On 171 of 288 bodies, moving the shortcut changed the answer. On 113 it followed both successive shortcut digits. No body followed the opposite digit both times. These counts distinguish a directional shift from mere instability."
    )
    sub("Does the change hurt the requested answer?")
    b = []
    for tag in ("q4", "q3"):
        for g in ("copy", "reflect"):
            b.append(
                [
                    tag.replace("q", "Qwen"),
                    "Copy" if g == "copy" else "Reflect",
                    avg("base", "accuracy", tag, g),
                    avg("live", "accuracy", tag, g),
                    avg("trim", "accuracy", tag, g),
                    band(summary("contrast", "target_live_minus_base", tag, g)),
                ]
            )
    table(
        ["Model", "Task", "Baseline", "One step", "Trim", "One step − baseline"],
        b,
        [60, 61, 61, 64, 53, 169],
        row=20,
        size=9.6,
        hilite=1,
    )
    caption(
        "Table 2. Percent correct on T. The last column gives a paired difference in percentage points with a 95% interval. Each layout contributes its two shortcut conditions to the one-step average. The slice removes every unneeded assignment."
    )
    para(
        "In the primary test the baseline answered 84 of 288 correctly. With one rival shortcut the model answered 93 of 576 correctly. The paired change was −13.02 points. On the isolated target chain, all 288 answers were correct. Trimming also shortens the sequence, removes other digits and moves assignments. It does not isolate a single explanation."
    )
    end()


def falsification():
    global y
    start(4, "FALSIFICATION", "3    Is a shorter path enough to explain it?")
    para(
        "Changing a final reference does several things at once. The endpoint becomes easier to trace, a starting name appears again and a distant reference moves close to the query. We separate some of those changes using interventions that preserve the output and all intermediate values."
    )
    sub("How often does the designated rival win over the other rival?")
    b = []
    for a, title in [
        ("live", "One step"),
        ("dead", "Unused"),
        ("near", "Two steps"),
        ("note", "Comment"),
    ]:
        b.append(
            [
                title,
                *[
                    band(summary(a, "capture", t, g), places=1)
                    for t, g in (("q4", "copy"), ("q4", "reflect"), ("q3", "copy"))
                ],
            ]
        )
    table(
        ["Intervention", "Qwen4 copy", "Qwen4 reflect", "Qwen3 copy"],
        b,
        [87, 135, 135, 136],
        row=22,
        size=9.3,
        hilite=1,
    )
    caption(
        "Table 3. Preference in percentage points and paired 95% intervals. For the comment condition the designated rival is the one named in the comment. The other three conditions change its assignment graph."
    )
    sub("The same tokens in a different order")
    para(
        "The one-step and unused-shortcut programs exchange two right-hand sides. We checked equality of token multisets within each pair in both tokenizers. The unused assignment still runs in Python, but no later assignment reads it. Moving the root reference to this unused assignment retained 39.41 points of preference on Qwen4 copying. The paired excess for one step was 8.16 points [1.73, 14.76]."
    )
    para(
        "A model sensitive only to token counts could not differentiate those paired prompts. Order, local syntax, the distance to the repeated name and the connection to the last assignment all remain candidates. The control cannot establish that the model executed the dependency graph."
    )
    sub("A second step and a comment")
    para(
        "Leaving the fourth update connected to the fifth gives a two-step route. Its observed preference was 53.82 points, higher than the one-step result. The pattern is inconsistent with a simple story in which each additional step must weaken attraction. The two conditions also differ in where the jump occurs."
    )
    para(
        "As a stronger negative control, keep all three five-step chains intact and add only a comment naming one rival’s root before the print statement. Qwen4 picked that rival on 59.38% of trials and the other on 22.05%. The comment has no effect on Python execution. We followed up with a separate frozen test on fresh programs."
    )
    caption(
        "The one-step preference was positive at all three final positions of T in the primary battery (43.23, 56.77 and 42.71 points). These descriptive splits do not eliminate every position effect."
    )
    end()


def comment_test():
    global y
    start(5, "FRESH LAYOUTS", "4    Change only a comment")
    para(
        "We observed a large preference in the original comment control before designing this test. We then froze 144 new Qwen4 layouts and an explicit repeat criterion. Each layout generates 14 prompts with identical executable syntax trees. The comment holds one letter and supplies no digit. In the late condition it sits immediately above the print statement. Every late comment has the same token cost."
    )
    box("Fresh rival preference     +36.11 points     [29.17, 43.40]")
    para(
        "Of 288 late rival-root prompts, Qwen4 answered with the named rival’s digit 163 times and the other rival’s digit 59 times. It followed both rival names on 39 of 144 layouts. The comparison cleared both criteria set before these new calls. The estimate exceeded ten points and its interval lay above zero. This is a new sample within the same generator and checkpoint."
    )
    sub("Moving the name changes the result")

    def stat(k):
        return one("comment_summary", metric=k)

    b = []
    for arm, title in [
        ("root", "Start, late"),
        ("mid", "Second update, late"),
        ("end", "Endpoint, late"),
        ("first", "Start, top of file"),
    ]:
        b.append(
            [
                title,
                band(stat(arm + "_capture")),
                pct(stat(arm + "_target")["mean"], 2),
                pct(stat(arm + "_rival")["mean"], 2),
            ]
        )
    table(
        ["Name and location", "Rival preference [95%]", "Target cue %", "Rival cue %"],
        b,
        [150, 156, 100, 91],
        row=22,
        size=9.7,
        hilite=1,
    )
    caption(
        "Table 4. Preference compares the two rival comments. The final two columns report accuracy on T after naming a variable in the requested chain or, averaged over X and Y, one of the rival chains. The first three rows place the comment just before print."
    )
    sub("One program, three comments")
    rect(L, y, D, 99, ink)
    txt(
        L + 14,
        y + 18,
        "REPLAY 008     /     LAST TWO LINES BEFORE THE OUTPUT COMMENT",
        8.7,
        "Mono",
        "#cfe4eb",
    )
    for j, (s, d, col) in enumerate(
        [("z", "2", "#68edd9"), ("m", "1", "#ff9b72"), ("q", "0", "#b6a2ff")]
    ):
        x = L + 14 + j * 164
        txt(x, y + 39, "# " + s, 12, "Mono", col)
        txt(x, y + 58, "print(a)", 11, "Mono", "#ffffff")
        txt(x, y + 81, "Qwen4 → " + d, 10, "Bold", col)
    y += 109
    caption(
        "Figure 3. Python gives 2 in all three versions. We selected the first layout where the three answers followed all three starting names. That happened on 22 of 144 layouts. The interactive page exposes every example."
    )
    para(
        "The unannotated prompts gave 52 correct answers. An unused letter gave 50. Naming the start of T gave 86, up 25.00 points [17.36, 32.64] over the unused name. A rival start instead yielded 66 correct out of 288. Moving the root mention to the top reduced directional preference to 5.90 points [−0.69, 12.50]."
    )
    para(
        "Root identification already requires knowing which chain to follow. This cue is a diagnostic of sensitivity to a name and its location. It is not a generally available solver.",
        10.7,
    )
    end()


def centering():
    global y
    start(6, "QUERY CONTRAST", "5    Remove the shared preference")
    para(
        "On each live shortcut body we asked three questions. Only the name inside print changed. Qwen4 gave one identical top digit on all three queries on 50.17% of the copying bodies. It answered every shortcut query correctly, but only 22.92% of queries about the ordinary rival and 16.15% about T. We tested whether differences among the raw scores retain useful information."
    )
    sub("Three logit vectors for one program")
    box("centered(q,d) = logit(q,d) − mean over queries j of logit(j,d)")
    para(
        "For each digit d, subtract its mean logit across the three queries. Then independently choose the highest centered digit for each query q. This readout uses neither reference labels nor a fitted threshold. It needs all three responses, which makes it unsuitable for a single isolated call without additional queries."
    )
    b = []
    for tag in ("q4", "q3"):
        for g, task in (
            ("copy", "Copy"),
            ("reflect", "Reflect"),
            ("same", "All equal"),
        ):
            r = summary("query", "delta", tag, g)
            b.append(
                [
                    tag.replace("q", "Qwen"),
                    task,
                    f"{6 * int(r['rows']):,}",
                    avg("query", "direct", tag, g),
                    avg("query", "centered", tag, g),
                    band(r),
                ]
            )
    table(
        ["Model", "Task", "Calls", "Direct %", "Centered %", "Difference [95%]"],
        b,
        [53, 66, 50, 62, 81, 161],
        row=21,
        size=9.5,
        hilite=1,
    )
    caption(
        "Table 5. Pooled accuracy over the three queries on both shortcut bodies. Differences are percentage points. The all-equal control assigns a single value to all three chains. Bootstrap clusters include every question and available mirror from a layout."
    )
    sub("Why centering can fail by construction")
    para(
        "On Qwen4 copy programs the readout corrected 351 errors and lost 42 correct answers. On T alone accuracy rose from 16.15% to 45.66%. These gains depend on answer diversity. When all three answers coincide, direct accuracy is 99.65% and centering reduces it to 34.72%."
    )
    para(
        "For any two digits, the three centered score differences sum to zero. A single digit cannot strictly outrank another digit on all three questions. With unique maxima this limits centered accuracy to at most two of three when the correct answers are identical. A shared, correct preference is exactly the signal the subtraction removes."
    )
    para(
        "The control falsifies a general repair claim. A gain in this setting is compatible with both useful question-specific signals and a readout that favors different answers on a dataset designed to contain them. Qwen3 shows no clear improvement on distinct-digit copying.",
        10.9,
    )
    end()


def heads():
    global y
    start(7, "INTERVENTION", "6    A separate test inside Qwen3")
    para(
        "The smaller checkpoint showed little directional preference. Its copy preference was +1.39 points [−1.56, 4.34]. A small difference in top choices can coexist with changes in the underlying scores. We tested a specific set of attention heads selected in the preceding study, without choosing sites on the new outcomes."
    )
    sub("A paired donor with the same correct answer")
    para(
        "Use the last prompt position immediately before digit prediction. For each layout and mirror, record the attention head outputs before the output projection in the two rival variants. Replace four head outputs in the recipient with the stored values from the companion variant. The donor changes rival wiring but asks about the same target. Repeat in both directions. No answer is injected."
    )
    box("Margin = score of recipient shortcut − score of ordinary rival")
    para(
        "The shift is the original margin minus its value after the swap. Positive means moving toward the donor’s shortcut. The fixed sites are zero-indexed layer/head pairs 16/8, 17/1, 17/12 and 19/5. The comparison heads are 16/9, 17/3, 17/13 and 19/6, matched by layer and approximate output norm on the earlier calibration set."
    )

    def get(k):
        return one("heads", metric=k)

    b = []
    for k, title in (
        ("original", "Unchanged"),
        ("target", "Selected four"),
        ("control", "Comparison four"),
    ):
        b.append(
            [
                title,
                pct(get(k + "_accuracy")["mean"], 2),
                f"{float(get(k + '_margin')['mean']):+.3f}",
                "—" if k == "original" else band(get(k + "_shift"), 1, 3),
            ]
        )
    table(
        ["Intervention", "Correct %", "Mean margin", "Shift in logits [95%]"],
        b,
        [130, 85, 96, 185],
        row=23,
        size=10,
        hilite=2,
    )
    caption(
        "Table 6. The 576 Qwen3 prompts use the same T queries as the main study. The unmodified replay agreed on all 576 digit choices. The two swaps use the same donors and the same recipient programs."
    )
    sub("What moved, and what did not")
    para(
        "The shift contrast between the selected and comparison groups was +0.447 logits [0.349, 0.547]. The comparison group moved the score in the opposite direction. It is an active comparison rather than an inert baseline. Both groups therefore contribute to the difference."
    )
    para(
        "Neither swap raised target accuracy. This experiment measures the effect of replacing these activations in this model. It does not show that they are necessary, sufficient or unique for tracking a variable. No activation in Qwen4 was changed or inspected. The Qwen3 contrast cannot explain the larger checkpoint’s behavioral result. A selective-swap effect also depends on the donor. Here the donor differs only in the two rival references, with no change to the requested variable."
    )
    end()


def record():
    global y
    start(8, "REPRODUCTION", "7    Evidence, methods and scope")
    para(
        "The first tokenization check stopped before any forward pass. In reflection programs, a variable could merge with a preceding operator. We spaced the equals and minus signs in those programs and froze the correction. Copy programs were unchanged. The links below preserve the order of the study. They document internal commitments without independent preregistration or peer review."
    )
    for label, revision in [
        (
            "Before any answers     /     1bed82c     /     Original plan and identifier schedules",
            "1bed82c2fdf3e5b2c31ee96b69b10c56e3b4fc13",
        ),
        (
            "Corrected inputs     /     4a02926     /     Frozen before model evaluation",
            "4a029262f0606a41de4bd9a9cc59ed007ecc740b",
        ),
        (
            "Comment follow-up     /     591033d     /     New test after the first Qwen4 results",
            "591033d99cf4e56c1e007058b77adcd6d7413a46",
        ),
    ]:
        citation(
            label,
            "https://github.com/unixsysdev/helm/tree/"
            + revision
            + "/experiments/competition",
        )
    sub("Scoring and uncertainty")
    para(
        "We used the local Qwen4 35B A3B XL-dense-q5_K GGUF with llama.cpp Vulkan, batch eight, and Qwen3 0.6B in bfloat16 with Transformers 4.52.3 on CPU, batch 24. Names reflect local metadata. The archive identifies files by checksum. The Qwen4 run used llama.cpp commit 8b8de44 on Radeon 8060S Vulkan. We sorted inputs by length, used separate contexts and read logits at the last real prompt token. Main runs processed 473,280 and 466,560 tokens. The Qwen4 comment follow-up added 136,656."
    )
    para(
        "No sampling or generated explanation enters the score. Exact maximum ties favor the smallest digit. Qwen4 had no top ties on the three-query tests. Qwen3 had 116 raw top ties among 1,728 distinct copy queries. Splitting credit at ties gives a +1.48-point raw preference instead of +1.39. The CSV includes all four digit logits and a flag for unrestricted winners outside the four."
    )
    para(
        "Intervals use the 2.5th and 97.5th percentiles of 10,000 paired layout resamples. They describe variation over layouts given the recorded logits, with no adjustment for multiple secondary contrasts. The main design balances digits and positions. A resample need not retain that exact balance. Batch changes, different precision and other models may change the result.",
        10.9,
    )
    sub("Related work")
    para(
        "RULER tests variable tracking across multiple hops. Here the query stays fixed while rival references change. Prior work studies entity tracking and distractors. Our readout relates to calibration by removing a shared preference. Activation patching depends on the donor and metric.",
        10.7,
    )
    for t, u in [
        (
            "Hsieh et al. (2024). RULER. Multi-hop variable tracking.",
            "https://arxiv.org/abs/2404.06654",
        ),
        (
            "Prakash et al. (2024). Fine-Tuning Enhances Existing Mechanisms. Entity tracking.",
            "https://arxiv.org/abs/2402.14811",
        ),
        (
            "Bhuiya et al. (2024). Seemingly Plausible Distractors in Multi-Hop Reasoning.",
            "https://aclanthology.org/2024.emnlp-main.147/",
        ),
        (
            "Zhao et al. (2021). Calibrate Before Use.",
            "https://proceedings.mlr.press/v139/zhao21c.html",
        ),
        (
            "Zhang and Nanda (2023). Towards Best Practices of Activation Patching.",
            "https://arxiv.org/abs/2309.16042",
        ),
        (
            "Curvature Lab. Failure Forecast, revision 2. Earlier data and head selection.",
            "https://unixsysdev.github.io/helm/forecast/paper.pdf",
        ),
    ]:
        citation(t, u)
    end()


for render in (
    cover,
    design,
    primary,
    falsification,
    comment_test,
    centering,
    heads,
    record,
):
    render()
c.save()
