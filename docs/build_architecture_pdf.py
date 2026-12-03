"""Build the project architecture guide from the editable diagram and text below."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "architecture_guide.pdf"
PAGE = landscape(A4)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="GuideTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=19, leading=23, spaceAfter=5))
styles.add(ParagraphStyle(name="GuideSubtitle", parent=styles["Normal"], fontSize=10, leading=13, textColor=colors.HexColor("#44546A"), alignment=TA_CENTER))
styles.add(ParagraphStyle(name="GuideHeading", parent=styles["Heading2"], fontSize=13, leading=16, spaceBefore=10, spaceAfter=6))
styles.add(ParagraphStyle(name="GuideBody", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=5))
styles.add(ParagraphStyle(name="GuideSmall", parent=styles["Normal"], fontSize=8.3, leading=11))


def p(text, style="GuideBody"):
    return Paragraph(text, styles[style])


def section(title):
    return p(title, "GuideHeading")


def footer(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(20 * mm, 10 * mm, "ADAS Meta-Agent Search | architecture design guide")
    canvas.drawRightString(PAGE[0] - 20 * mm, 10 * mm, str(document.page))
    canvas.restoreState()


def styled_table(rows, widths):
    table = Table([[p(str(cell), "GuideSmall") for cell in row] for row in rows], colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0FA")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def build():
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=PAGE, leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=16 * mm, bottomMargin=17 * mm,
        title="ADAS Meta-Agent Search: Architecture and Design",
        author="Ryan Widjaya - project design notes",
    )
    story = []

    # Page 1: a complete file-level picture, without clipped node text.
    story += [
        p("ADAS Meta-Agent Search: architecture and design", "GuideTitle"),
        p("A file-level map of the planned small-scale reimplementation", "GuideSubtitle"),
        Spacer(1, 3 * mm),
    ]
    diagram = Image(str(HERE / "architecture_flow.png"))
    image_width, image_height = diagram.imageWidth, diagram.imageHeight
    diagram.drawWidth = 205 * mm
    diagram.drawHeight = image_height * diagram.drawWidth / image_width
    story += [diagram, Spacer(1, 1 * mm)]
    story += [p("<b>Read the loop:</b> evaluate seed agents, store their results, propose a new design from the archive, run and grade it, then update the archive. The run-agent box includes the baseline evaluator and the planned generated-code runner. The dashed arrow shows the LLM client also serving design search; <b>src/search.py</b> coordinates archive updates.", "GuideSmall")]

    # Page 2: teach the core concepts using the user's three-part intuition.
    story += [PageBreak(), section("1. Start from the three-part ADAS model")]
    story += [p("Your paper-level model is correct: ADAS has a <b>search space</b>, a <b>search algorithm</b>, and an <b>evaluator</b>. These are responsibilities, not necessarily one Python file each.")]
    story += [styled_table([
        ["Concept", "Intuitive meaning", "Project implementation"],
        ["Search space", "All agent workflows that can be expressed under the allowed interface and tools.", "Python forward(task) programs that may arrange LLM calls, prompts, voting, critique, and bounded loops."],
        ["Search algorithm", "Chooses what design to try next using previous evidence.", "src/search.py prompts a meta-agent LLM with the archive, requests candidate code, and coordinates evaluation."],
        ["Evaluator", "Measures whether a proposed design works on the target task.", "evals/datasets.py selects fixed questions; src/candidate_runner.py executes the code; evals/grader.py scores answers."],
    ], [30 * mm, 100 * mm, 115 * mm])]
    story += [section("2. Your intuition, with three refinements")]
    story += [
        p("<b>Seeds and archive.</b> The hand-written designs in src/seeds.py are initial examples <i>inside</i> the search space. Evaluate them, then put their code and results in the archive. Each new candidate adds another tried point to that archive. The archive grows; the allowed code space usually does not."),
        p("<b>Learning from history.</b> The archive acts like examples and feedback in the meta-agent's prompt. It changes what the LLM is likely to propose next. It is not a training dataset for weight updates; the underlying model remains fixed during this project."),
        p("<b>Two levels of agents.</b> The meta-agent proposes a solving architecture. A candidate solving agent answers dataset questions. The shared LLM client makes model calls for both levels; it does not itself define the workflow or perform the search."),
    ]
    story += [section("3. One complete search iteration")]
    story += [p("Read past agent code and validation outcomes from the archive; ask the meta-agent for a new design; parse and check its forward(task) code; run it on the same validation questions; compare outputs with hidden reference answers; record score, usage, and errors; add the candidate to the archive. Repeat within a fixed generation and cost budget.")]

    # Page 3: the practical file boundaries and experimental guardrails.
    story += [PageBreak(), section("4. Why each file exists")]
    story += [styled_table([
        ["File or folder", "Single responsibility"],
        ["src/llm_client.py", "Send a model request and return response plus usage. Role instructions can differ per call."],
        ["src/seeds.py", "Define human-designed baseline workflows, such as one-call reasoning or voting."],
        ["src/search.py", "Propose candidates, organize validation evaluations, and update the archive."],
        ["src/candidate_runner.py", "Execute generated code in a separate bounded process and capture failures."],
        ["evals/datasets.py", "Choose fixed validation and held-out question samples."],
        ["evals/grader.py", "Extract a candidate's final answer and compare it with the reference."],
        ["evals/run_baselines.py", "Run the hand-written seeds on identical questions and record per-question outcomes."],
        ["results/", "Store candidate source, per-question outcomes, scores, usage, and errors."],
        ["analysis/", "Read saved results to compare accuracy, LLM calls, tokens, and failure modes."],
    ], [58 * mm, 187 * mm])]
    story += [section("5. Contracts and boundaries to preserve")]
    story += [
        p("<b>Candidate contract:</b> every baseline and generated agent must accept the same task information and return an answer in a gradeable format. The concrete forward(task) signature and permitted helpers are the search-space boundary."),
        p("<b>Question separation:</b> only validation questions guide search. Keep the held-out test questions and their answers out of the meta-agent prompt; use them after selecting the winning design."),
        p("<b>Execution boundary:</b> generated Python can fail or hang. Candidate execution must enforce limits and report failure to the search loop. A timeout around in-process exec is not a security sandbox."),
        p("<b>Research scope:</b> the planned GSM8K search and optional MBPP transfer are a small-scale study of ADAS, not a reproduction of the paper's reported MGSM experiments or scores."),
    ]
    story += [Spacer(1, 2 * mm), p("<b>Implementation status:</b> this PDF documents the intended design. The dataset loader, numeric grader, LLM client, seed agents, and baseline evaluator exist. Candidate execution and search are still skeletons; live scores have not yet been collected.", "GuideSmall")]

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    build()
