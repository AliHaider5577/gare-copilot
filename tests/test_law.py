"""Law parsing tests on HTML shaped like Normattiva's API output."""

from gare_copilot.law.fetch import parse_article

HTML_106 = """<div class="bodyTesto"><h2 class="preamble-title-akn"></h2><h2 class="article-num-akn" id="art_106">Art. 106</h2>
<div class="article-heading-akn"> Garanzie per la partecipazione alla procedura</div>
<span class="art-just-text-akn"><br> <br> 1. L'offerta &egrave; corredata da una garanzia provvisoria pari al 2 per cento.
<br> 2. La cauzione &egrave; costituita presso l'istituto. <div class="ins-akn">((Testo aggiunto.))</div>
<br> 3. Terzo comma.</span></div>"""


def test_parse_article_keeps_paragraphs_and_removes_amendment_markers():
    a = parse_article(HTML_106)
    assert a["num"] == "Art. 106" and a["heading"] == "Garanzie per la partecipazione alla procedura"
    lines = a["text"].split("\n")
    assert lines[0].startswith("1. L'offerta è corredata") and any(x.startswith("3.") for x in lines)
    assert "((" not in a["text"] and "Testo aggiunto." in a["text"]


def test_parse_article_one_drops_the_preamble():
    h = ('<div><h2 class="article-num-akn">Art. 1</h2><span>IL PRESIDENTE DELLA REPUBBLICA<br>Visti gli articoli...<br>'
         'Emana il seguente decreto legislativo:<br>Art. 1.<br>Principio del risultato.<br>1. Le stazioni appaltanti perseguono il risultato.</span></div>')
    a = parse_article(h)
    assert "PRESIDENTE" not in a["text"] and a["text"].startswith("1. Le stazioni appaltanti")


from gare_copilot.law.questions import QUESTIONS  # noqa: E402
from gare_copilot.law.rag import (  # noqa: E402
    Chunk,
    LawIndex,
    answer,
    chunk_article,
    key_found,
    split_commi,
    translate_query,
)


def test_split_commi_and_chunk_ids():
    text = "1. Primo comma lungo.\na) lettera a;\nb) lettera b.\n2. Secondo.\n2-bis. Inserito.\n3. Terzo."
    assert [n for n, _ in split_commi(text)] == ["1", "2", "2-bis", "3"]
    rec = {"label": "106", "heading": "Garanzie", "text": text}
    assert [c.id for c in chunk_article(rec)] == ["art. 106"]                 # short article: one chunk
    long = "\n".join(f"{i}. " + "parola " * 120 for i in range(1, 7))
    ids = [c.id for c in chunk_article({"label": "50", "heading": "Procedure", "text": long}, max_chars=1500)]
    assert ids[0].startswith("art. 50, c. 1") and len(ids) >= 2 and all(i.startswith("art. 50, c.") for i in ids)
    assert chunk_article({"label": "109", "heading": "", "text": ""}) == []


def test_questions_are_complete():
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS) >= 35
    assert all(q.gold for q in QUESTIONS if q.answerable) and all(not q.gold for q in QUESTIONS if not q.answerable)
    assert sum(not q.answerable for q in QUESTIONS) >= 4


class FakeLLM:
    provider, model = "fake", "f1"

    def __init__(self, data):
        self.data, self.calls = data, 0

    def chat_json(self, prompt, schema=None, validate=None, **kw):
        self.calls += 1
        ok = validate(self.data) is None
        return type("R", (), {"data": self.data if ok else None, "error": None if ok else "bad", "seconds": 0.1,
                              "input_tokens": 10, "output_tokens": 5})()


def test_answer_flags_invented_citations_and_caches(tmp_path):
    chunks = [Chunk("art. 106", "106", "Garanzie", "Art. 106 - Garanzie\n1. garanzia provvisoria pari al 2 per cento.")]
    llm = FakeLLM({"answerable": True, "answer": "Il 2%.", "citations": ["art. 106", "art. 999"], "quote_it": "pari al 2 per cento"})
    out = answer(llm, "Quanto è la garanzia provvisoria?", chunks, tmp_path / "c.json")
    assert out["ok"] and out["invalid_citations"] == ["art. 999"]
    answer(llm, "Quanto è la garanzia provvisoria?", chunks, tmp_path / "c.json")
    assert llm.calls == 1                                                   # second call served from cache
    bad = FakeLLM({"answer": "no flag"})
    assert answer(bad, "x?", chunks, tmp_path / "c2.json")["ok"] is False   # invalid output is not cached
    assert not (tmp_path / "c2.json").exists()
    tr = FakeLLM({"query_it": "garanzia provvisoria importo"})
    assert translate_query(tr, "How large is the bid bond?", tmp_path / "t.json") == "garanzia provvisoria importo"


def test_law_index_keyword_search():
    chunks = [Chunk("art. 106", "106", "Garanzie", "Art. 106 - Garanzie per la partecipazione\n1. garanzia provvisoria 2 per cento"),
              Chunk("art. 119", "119", "Subappalto", "Art. 119 - Subappalto\n1. il subappalto è ammesso"),
              Chunk("art. 18", "18", "Contratto", "Art. 18 - Il contratto e la sua stipulazione\n3. trentacinque giorni")]
    idx = LawIndex(chunks)
    assert idx.search("subappalto", "bm25", k=1)[0].id == "art. 119"
    assert idx.search("garanzia provvisoria", "bm25", k=1)[0].id == "art. 106"


def test_key_found_needs_units_for_small_numbers():
    assert key_found("La garanzia è pari al 2 per cento.", ("2",)) and key_found("It is 2% of the value.", ("2",))
    assert not key_found("Secondo l'art. 2 del codice.", ("2",))
    assert key_found("fino a 150.000 euro", ("150.000",)) and key_found("35 giorni", ("35",))


def test_citation_supported_accepts_narrower_paragraphs():
    from gare_copilot.law.rag import Chunk, citation_supported
    chunks = [Chunk("art. 108, c. 5-6", "108", "h", "t", ("5", "6")),
              Chunk("art. 120, c. 2-5", "120", "h", "t", ("2", "3", "4", "5")),
              Chunk("art. 53", "53", "h", "t")]
    assert citation_supported("art. 108, c. 5", chunks)
    assert citation_supported("art. 120, c. 3", chunks)
    assert citation_supported("art. 53, c. 4", chunks)        # chunk holds the whole article
    assert not citation_supported("art. 108, c. 2", chunks)   # paragraph not retrieved
    assert not citation_supported("art. 71", chunks)          # article not retrieved


def test_law_tokenizer_keeps_procurement_terms():
    from gare_copilot.match.text import STOP_LAW, stem_law, tokenize
    assert tokenize("affidare direttamente", STOP_LAW, stem_law) == tokenize("affidamento diretto", STOP_LAW, stem_law)
    assert tokenize("affidamento diretto dei lavori") != tokenize("affidamento diretto dei lavori", STOP_LAW)


def test_fusion_keeps_each_methods_top_hit():
    import numpy as np

    from gare_copilot.law.rag import fuse_with_floor
    bm25 = np.array([7, 1, 2, 3, 4])          # keyword search: passage 7 first
    dense = np.array([1, 2, 3, 4, 5])          # meaning search: never sees passage 7
    out = fuse_with_floor([bm25, dense], n=10, k=3)
    assert 7 in out and 1 in out and len(out) == 3
    assert fuse_with_floor([np.array([1, 2]), np.array([1, 3])], n=5, k=2)[0] == 1
