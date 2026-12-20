"""Gradio app: four tabs on top of the same tools the notebooks evaluated.

  Cerca gare / Find tenders     search + filters, then a prediction for a chosen tender   (no LLM needed)
  Chiedi / Ask                  the agent from notebook 05, with its steps shown          (LLM)
  Codice appalti / Law          answers from D.Lgs. 36/2023 with checked citations         (LLM)
  Info                          data, licences, limits

Run:  gare-app    (or python app.py)  ->  http://127.0.0.1:7860
"""

from __future__ import annotations

import gradio as gr

from .services import CONTRACT_TYPES, REGION_CHOICES, Services, law_md, prediction_md, steps_md, t, tenders_table

ALL = "—"
VALUE_BANDS = {  # simpler than two number boxes, and matches the thresholds companies think in
    "—": (None, None),
    "< 40.000 €": (None, 40_000),
    "40.000 – 140.000 €": (40_000, 140_000),
    "140.000 – 1.000.000 €": (140_000, 1_000_000),
    "1 – 5,4 M €": (1_000_000, 5_382_000),
    "> 5,4 M € (soglia UE · EU threshold)": (5_382_000, None),
}

EXAMPLES_IT = [
    "Trova gare aperte per manutenzione del verde pubblico in Toscana e dimmi il ribasso previsto per la migliore.",
    "Quanti lotti competitivi di lavori sono stati pubblicati in Puglia nel 2025?",
    "Qual è la garanzia provvisoria richiesta per partecipare a una gara?",
]
EXAMPLES_EN = [
    "Find open tenders for IT security services in Lombardy.",
    "Which region had the most competitive tenders for cleaning services in 2025?",
    "Can a contracting authority directly award a 100,000 euro services contract?",
]


def info_md(s: Services) -> str:
    return f"""
### Gare Copilot

**IT:** assistente per le imprese che partecipano agli appalti pubblici italiani: trova gare aperte, stima il ribasso
vincente e il numero di concorrenti, risponde sul Codice dei contratti con le citazioni degli articoli.

**EN:** an assistant for companies bidding on Italian public tenders: it finds open tenders, estimates the winning
discount and the number of competitors, and answers questions on the procurement code with article citations.

| | |
|---|---|
| Tender data | ANAC open data (dati.anticorruzione.it), CC BY-SA 4.0 · built on **{s.data_date}** · 2024 onwards |
| Open tenders | **{len(s.tools.open):,}** competitive lots open on **{s.tools.as_of}** (deadline not passed, no outcome yet) |
| Law | D.Lgs. 36/2023 from Normattiva open data, CC BY 4.0 · unofficial text |
| Search | BM25 + multilingual-e5-small (local) |
| Predictions | scikit-learn gradient boosting, calibrated p10-p90 range (~80% coverage on 2026 tenders) |
| Language model | {getattr(s.llm, 'model', 'not configured')} · used only for the agent and the law tab |

**Limits:** predictions are estimates, not guarantees · law answers are not legal advice · ANAC data can be incomplete
or late (about 4% of lots with a future deadline were already awarded, so they are excluded).

Code and evaluation: [github.com/AliHaider5577/gare-copilot](https://github.com/AliHaider5577/gare-copilot)
"""


def build_ui(s: Services) -> gr.Blocks:
    with gr.Blocks(title="Gare Copilot") as demo:
        gr.Markdown("# Gare Copilot\nGare d'appalto pubbliche italiane · Italian public tenders")
        lang = gr.Radio([("Italiano", "it"), ("English", "en")], value="it", label="Lingua delle risposte · Answer language")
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
            if not (d or "").strip():
                return t("empty", lg), gr.update(visible=False), [], gr.update(choices=[], value=None), ""
            lo, hi = VALUE_BANDS.get(bnd, (None, None))
            ct = None if typ == ALL else next(k for k, v in CONTRACT_TYPES.items() if typ.startswith(v[0]))
            res = s.search(d, None if reg == ALL else reg, ct, lo, hi)
            rows = res["results"]
            msg = t("found", lg, n=res["open_lots_matching_filters"], k=len(rows)) if rows else t("no_results", lg)
            choices = [(f"{r['cig']} · {r['title'][:70]}", r["cig"]) for r in rows]
            return (msg, gr.update(value=tenders_table(rows, lg), visible=bool(rows)), rows,
                    gr.update(choices=choices, value=choices[0][1] if rows else None), "")

        go.click(on_search, [desc, region, ctype, band, lang], [status, table, results_state, cig, pred])
        desc.submit(on_search, [desc, region, ctype, band, lang], [status, table, results_state, cig, pred])

        def on_predict(c, lg):
            return prediction_md(s.tools.predict_tender(c), lg) if c else t("pick_cig", lg)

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
            tr = s.agent.run(m, lang=lg)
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
