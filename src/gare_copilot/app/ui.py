"""Gradio app: four tabs on top of the same tools the notebooks evaluated.

  Cerca gare / Find tenders     search + filters, then a prediction for a chosen tender   (no LLM needed)
  Chiedi / Ask                  the agent from notebook 05, with its steps shown          (LLM)
  Codice appalti / Law          answers from D.Lgs. 36/2023 with checked citations         (LLM)
  Info                          data, licences, limits

Run:  gare-app    (or python app.py)  ->  http://127.0.0.1:7860
"""

from __future__ import annotations

import gradio as gr

from .services import (
    CONTRACT_TYPES,
    EXAMPLES_EN,
    EXAMPLES_IT,
    REGION_CHOICES,
    VALUE_BANDS,
    Services,
    info_md,
    law_md,
    prediction_md,
    steps_md,
    t,
    tenders_table,
)

ALL = "—"

def resolve_lang(choice: str, text: str | None) -> str:
    """'auto' = answer in the language the user wrote in."""
    from ..match.text import detect_lang
    if choice != "auto":
        return choice
    return detect_lang(text) if (text or "").strip() else "it"


def build_ui(s: Services) -> gr.Blocks:
    with gr.Blocks(title="Gare Copilot") as demo:
        gr.Markdown("# Gare Copilot\nGare d'appalto pubbliche italiane · Italian public tenders\n\n🤖 Assistente basato su intelligenza artificiale (Gemini): le risposte sono generate automaticamente e possono contenere errori. Verifica sempre sui documenti ufficiali. · AI assistant (Gemini): answers are generated automatically and may contain errors. Always check the official documents.")
        lang = gr.Radio([("Auto (come la domanda · same as the question)", "auto"), ("Italiano", "it"), ("English", "en")],
                        value="auto", label="Lingua delle risposte · Answer language")
        results_state = gr.State([])

        # ---------------------------------------------------------------- search
        with gr.Tab("Cerca gare · Find tenders"):
            with gr.Row():
                desc = gr.Textbox(label="Cosa fa la tua impresa? · What does your company do?", scale=3,
                                  placeholder="es. pulizia di uffici e scuole · e.g. office and school cleaning")
                region = gr.Dropdown([ALL] + [r.title() for r in REGION_CHOICES], value=ALL, label="Regione · Region")
            with gr.Row():
                ctype = gr.Dropdown([ALL] + [f"{v[0]} · {v[1]}" for v in CONTRACT_TYPES.values()], value=ALL,
                                    label="Tipo · Type")
                band = gr.Dropdown(list(VALUE_BANDS), value="—", label="Importo · Value")
                go = gr.Button("Cerca · Search", variant="primary")
            status = gr.Markdown()
            table = gr.Dataframe(interactive=False, wrap=True, visible=False,
                                 column_widths=["11%", "33%", "17%", "10%", "11%", "9%", "9%"])
            with gr.Row():
                cig = gr.Dropdown([], label="Gara · Tender (CIG)", scale=2)
                pred_btn = gr.Button("Prevedi ribasso e offerenti · Predict discount and bidders")
            pred = gr.Markdown()

        def on_search(d, reg, typ, bnd, lg):
            lg = resolve_lang(lg, d)
            if not (d or "").strip():
                return t("empty", lg), gr.update(visible=False), [], gr.update(choices=[], value=None), ""
            lo, hi = VALUE_BANDS.get(bnd, (None, None))
            ct = None if typ == ALL else next(k for k, v in CONTRACT_TYPES.items() if typ.startswith(v[0]))
            res = s.search(d, None if reg == ALL else reg, ct, lo, hi)
            rows = res["results"]
            msg = t("found", lg, n=res["open_lots_matching_filters"], k=len(rows)) if rows else t("no_results", lg)
            if res.get("keywords_it"):
                msg += "\n\n" + t("keywords", lg, kw=res["keywords_it"])
            if rows and not any(r["why"] for r in rows):
                msg += "\n\n⚠️ " + t("weak", lg)
            choices = [(f"{r['cig']} · {r['title'][:70]}", r["cig"]) for r in rows]
            return (msg, gr.update(value=tenders_table(rows, lg), visible=bool(rows)), rows,
                    gr.update(choices=choices, value=choices[0][1] if rows else None), "")

        go.click(on_search, [desc, region, ctype, band, lang], [status, table, results_state, cig, pred])
        desc.submit(on_search, [desc, region, ctype, band, lang], [status, table, results_state, cig, pred])

        def on_predict(c, lg):
            lg = "it" if lg == "auto" else lg
            return prediction_md(s.predict(c), lg) if c else t("pick_cig", lg)

        pred_btn.click(on_predict, [cig, lang], pred)

        # ---------------------------------------------------------------- agent
        with gr.Tab("Chiedi · Ask"):
            chat = gr.Chatbot(height=420, label="Gare Copilot")
            with gr.Row():
                msg = gr.Textbox(placeholder="Fai una domanda · Ask a question", scale=4, show_label=False)
                send = gr.Button("Invia · Send", variant="primary")
            with gr.Accordion("Passaggi dell'agente · Agent steps", open=False):
                steps = gr.Markdown()
            gr.Examples(EXAMPLES_IT + EXAMPLES_EN, inputs=msg)

        def on_ask(m, history, lg):
            lg = resolve_lang(lg, m)
            history = list(history or [])
            if not (m or "").strip():
                return history, "", ""
            history.append({"role": "user", "content": m})
            if s.agent is None:
                history.append({"role": "assistant", "content": t("no_llm", lg)})
                return history, "", ""
            if not s.take_llm_quota():
                history.append({"role": "assistant", "content": t("limit", lg)})
                return history, "", ""
            tr = s.ask(m, lg)
            history.append({"role": "assistant", "content": tr.answer or f"⚠️ {tr.error}"})
            return history, "", steps_md(tr, lg)

        send.click(on_ask, [msg, chat, lang], [chat, msg, steps])
        msg.submit(on_ask, [msg, chat, lang], [chat, msg, steps])

        # ---------------------------------------------------------------- law
        with gr.Tab("Codice appalti · Procurement law"):
            q = gr.Textbox(label="Domanda sul D.Lgs. 36/2023 · Question about D.Lgs. 36/2023",
                           placeholder="es. Quanto deve essere la garanzia provvisoria?")
            law_btn = gr.Button("Rispondi · Answer", variant="primary")
            law_out = gr.Markdown()

        def on_law(question, lg):
            lg = resolve_lang(lg, question)
            if not (question or "").strip():
                return t("empty", lg)
            if s.llm is None:
                return t("no_llm", lg)
            if not s.take_llm_quota():
                return t("limit", lg)
            return law_md(s.ask_law(question, lg), lg)

        law_btn.click(on_law, [q, lang], law_out)
        q.submit(on_law, [q, lang], law_out)

        with gr.Tab("Info"):
            gr.Markdown(info_md(s))
    return demo


def main():
    import argparse
    import os

    from .services import load_services

    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no usage data sent to Gradio
    ap = argparse.ArgumentParser(description="Gare Copilot web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    print("Loading data, models and the law index...")
    build_ui(load_services()).queue(default_concurrency_limit=2).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
