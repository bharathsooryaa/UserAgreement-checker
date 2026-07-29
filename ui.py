"""Gradio web UI for the TOS clause fairness classifier.

Usage:
    python ui.py                  # opens browser at http://127.0.0.1:7860
    python ui.py --share          # creates a public shareable link
"""

import argparse
import sys
import time
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402
from agent.bert_classifier import BERTClassifier  # noqa: E402


# ── Warm-up: load BERT and optionally RAG/explainer ────────────────────────

print("Loading BERT classifier from Hugging Face Hub...")
bert = BERTClassifier()
print(f"  Model loaded on {bert._device}")

retriever = None
explainer = None
_rag_available = False

try:
    from rag.retriever import Retriever
    from agent.explainer import ExplanationGenerator, check_connection

    ok, msg = check_connection()
    if ok:
        retriever = Retriever()
        explainer = ExplanationGenerator()
        _rag_available = True
        print(f"  LM Studio connected — explanations enabled")
    else:
        print(f"  LM Studio: {msg}")
        print(f"  Running BERT-only mode (no explanations)")
except Exception as e:
    print(f"  RAG/explainer not available: {e}")
    print(f"  Running BERT-only mode")


# ── Core logic ─────────────────────────────────────────────────────────────

LABEL_COLORS = {
    "clearly_fair": "#22c55e",        # green
    "potentially_unfair": "#f59e0b",  # amber
    "clearly_unfair": "#ef4444",      # red
}

LABEL_EMOJI = {
    "clearly_fair": "✅",
    "potentially_unfair": "⚠️",
    "clearly_unfair": "🚫",
}


def classify_clause(clause: str, enable_explanation: bool, k: int):
    """Run the full pipeline and return Gradio outputs."""
    if not clause.strip():
        yield (
            gr.update(visible=False),  # result_section
            "",                         # label_html
            gr.update(value=None),      # confidence_plot
            "",                         # explanation_text
            "",                         # examples_md
            "", "", "",                 # individual bars
        )
        return

    # Step 1: BERT classification
    t0 = time.monotonic()
    label, confidence = bert.classify(clause.strip())
    bert_latency = time.monotonic() - t0

    # Build label HTML
    color = LABEL_COLORS.get(label, "#6b7280")
    emoji = LABEL_EMOJI.get(label, "")
    label_html = f"""
    <div style="text-align:center; margin:10px 0;">
        <span style="font-size:2em;">{emoji}</span>
        <h2 style="color:{color}; margin:5px 0;">{label.replace('_', ' ').title()}</h2>
        <span style="color:#888; font-size:0.85em;">BERT latency: {bert_latency:.3f}s</span>
    </div>
    """

    # Confidence scores as a bar chart
    conf_data = {
        "Label": [lbl.replace("_", " ").title() for lbl in config.LABELS],
        "Confidence": [confidence[lbl] * 100 for lbl in config.LABELS],
    }

    # Individual bar values for the row display
    bar_fair = confidence.get("clearly_fair", 0) * 100
    bar_pot = confidence.get("potentially_unfair", 0) * 100
    bar_clear = confidence.get("clearly_unfair", 0) * 100

    # Build confidence bars HTML
    def _bar(lbl, pct, is_pred):
        c = LABEL_COLORS.get(lbl, "#6b7280")
        w = max(pct, 2)  # min width so label is visible
        border = "3px solid #fff" if is_pred else "1px solid #444"
        return f"""
        <div style="margin:4px 0;">
            <div style="display:flex; justify-content:space-between; font-size:0.85em;">
                <span>{lbl.replace('_', ' ').title()}</span>
                <span style="font-weight:600;">{pct:.1f}%</span>
            </div>
            <div style="background:#2a2a2a; border-radius:6px; height:22px; {border};">
                <div style="background:{c}; width:{w}%; height:100%; border-radius:4px;
                            transition: width 0.3s;"></div>
            </div>
        </div>"""

    bars_html = (
        _bar("clearly_fair", bar_fair, label == "clearly_fair") +
        _bar("potentially_unfair", bar_pot, label == "potentially_unfair") +
        _bar("clearly_unfair", bar_clear, label == "clearly_unfair")
    )

    # Step 2 & 3: RAG + Explanation (if enabled and available)
    explanation_text = ""
    examples_md = ""

    if not enable_explanation:
        explanation_text = (
            "*💡 Enable the **\"Generate explanation\"** toggle above to get AI-generated "
            "explanations for each classification.*"
        )
    elif not _rag_available:
        explanation_text = (
            "*⚠️ Explanations require **LM Studio** to be running. "
            "Start LM Studio and reload the app to enable this feature.*"
        )
    elif retriever and explainer:
        try:
            examples = retriever.retrieve_stratified(clause.strip(), k=k)
            result = explainer.explain(clause.strip(), label, confidence, examples)
            explanation_text = result.explanation
            sml_latency = result.latency_s

            if examples:
                lines = ["### 📚 Retrieved examples used for explanation\n"]
                for i, ex in enumerate(examples, 1):
                    preview = ex.text if len(ex.text) <= 120 else ex.text[:117] + "..."
                    lines.append(
                        f"**[{i}]** `[{ex.label}]` *(d={ex.score:.3f})*\n"
                        f"> {preview}\n"
                    )
                lines.append(f"\n*SML latency: {sml_latency:.3f}s*")
                examples_md = "\n".join(lines)
        except Exception as e:
            explanation_text = f"*❌ Explanation failed: {e}*"

    # Always wrap explanation with a heading so it's easy to find
    if explanation_text:
        explanation_text = f"## 📝 Explanation\n\n{explanation_text}"

    yield (
        gr.update(visible=True),   # result_section
        label_html,
        gr.BarPlot(value=conf_data, x="Label", y="Confidence",
                   color="Label", color_map={
                       "Clearly Fair": LABEL_COLORS["clearly_fair"],
                       "Potentially Unfair": LABEL_COLORS["potentially_unfair"],
                       "Clearly Unfair": LABEL_COLORS["clearly_unfair"],
                   },
                   title="Confidence Scores (%)", y_lim=[0, 100]),
        explanation_text,
        examples_md,
        bars_html,
        f"{bar_fair:.1f}%",
        f"{bar_pot:.1f}%",
        f"{bar_clear:.1f}%",
    )


# ── Gradio UI ──────────────────────────────────────────────────────────────

EXAMPLES = [
    ["You agree to binding arbitration in New York County, New York.", True, 5],
    ["We may change these terms at any time without notice.", True, 5],
    ["Terms of Service Last Modified: 2024-01-15.", True, 5],
    ["We reserve the right to terminate your account for any reason without liability.", True, 5],
    ["Your privacy is important to us. We do not sell your personal data.", False, 5],
]

CUSTOM_CSS = """
.gradio-container { max-width: 900px !important; margin: 0 auto; }
.result-box { background: #1e1e1e; border-radius: 12px; padding: 20px; margin: 10px 0; }
footer { display: none !important; }
"""

with gr.Blocks(title="TOS Fairness Checker") as demo:
    gr.Markdown(
        f"""
        # 📜 TOS Clause Fairness Checker
        Paste a Terms of Service clause to check if it's **fair**, **potentially unfair**,
        or **clearly unfair** — powered by a fine-tuned BERT classifier.

        {"✅ **AI explanations enabled** — LM Studio is connected." if _rag_available else "⚠️ **AI explanations unavailable** — start LM Studio and reload the app to enable explanations."}
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            clause_input = gr.Textbox(
                label="TOS Clause",
                placeholder="Paste a clause here, e.g. 'We may change these terms at any time without notice.'",
                lines=3,
            )
            with gr.Row():
                if _rag_available:
                    explain_toggle = gr.Checkbox(
                        label="💡 Generate AI explanation",
                        info="Uses LM Studio to explain why the clause received its classification",
                        value=True,
                        interactive=True,
                    )
                else:
                    explain_toggle = gr.Checkbox(
                        label="💡 Generate AI explanation (unavailable — LM Studio not running)",
                        info="Start LM Studio and reload the app to enable explanations",
                        value=False,
                        interactive=False,
                    )
                k_slider = gr.Slider(
                    minimum=1, maximum=10, value=5, step=1,
                    label="RAG examples",
                    visible=_rag_available,
                )
            submit_btn = gr.Button("🔍 Analyze", variant="primary", size="lg")

    # Results section
    with gr.Column(visible=False) as result_section:
        label_display = gr.HTML()

        with gr.Row():
            with gr.Column(scale=1):
                confidence_plot = gr.BarPlot(show_label=False)
            with gr.Column(scale=1):
                bars_display = gr.HTML()

        explanation_display = gr.Markdown()
        examples_display = gr.Markdown()

    # Hidden textboxes for individual bar values (not displayed directly)
    bar_fair_val = gr.Textbox(visible=False)
    bar_pot_val = gr.Textbox(visible=False)
    bar_clear_val = gr.Textbox(visible=False)

    # Examples at the bottom
    gr.Examples(examples=EXAMPLES, inputs=[clause_input, explain_toggle, k_slider])

    submit_btn.click(
        fn=classify_clause,
        inputs=[clause_input, explain_toggle, k_slider],
        outputs=[
            result_section, label_display, confidence_plot,
            explanation_display, examples_display,
            bars_display, bar_fair_val, bar_pot_val, bar_clear_val,
        ],
    )

    # Also trigger on Enter in the textbox
    clause_input.submit(
        fn=classify_clause,
        inputs=[clause_input, explain_toggle, k_slider],
        outputs=[
            result_section, label_display, confidence_plot,
            explanation_display, examples_display,
            bars_display, bar_fair_val, bar_pot_val, bar_clear_val,
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Create a public shareable link")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on")
    args = parser.parse_args()

    demo.queue()
    demo.launch(
        share=args.share,
        server_port=args.port,
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
