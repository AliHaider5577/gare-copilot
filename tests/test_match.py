"""Matching tests with a tiny corpus and a fake embedder (no model download, no data)."""

import numpy as np
import pandas as pd

from gare_copilot.match import (
    BM25Index,
    Matcher,
    is_relevant,
    lot_text,
    ndcg_at,
    overlap_at,
    precision_at,
    recall_at,
    rrf,
    tokenize,
    top_k,
)
from gare_copilot.match.expand import expand_query
from gare_copilot.match.profiles import PROFILES

TITLES = [
    "SERVIZIO DI PULIZIA E SANIFICAZIONE DEGLI UFFICI COMUNALI",
    "FORNITURA DI ARREDI SCOLASTICI: BANCHI E SEDIE",
    "LAVORI DI ASFALTATURA STRADE COMUNALI",
    "SVILUPPO E MANUTENZIONE SOFTWARE GESTIONALE",
    "SERVIZI DI PULIZIA PRESSO PRESIDI OSPEDALIERI",
]


def test_tokenize_folds_accents_drops_boilerplate_and_stems():
    assert tokenize("Servizio di PULIZIA presso l'università") == ["pulizi", "universit"]
    assert tokenize("manutenzioni") == tokenize("manutenzione")
    assert tokenize("Affidamento della fornitura di arredi") == ["arred"]


def test_bm25_ranks_matching_titles_first():
    idx = BM25Index(TITLES)
    s = idx.scores("pulizia uffici")
    assert np.argmax(s) == 0 and s[4] > 0 and s[2] == 0


def test_rrf_and_top_k():
    fused = rrf([np.array([2, 0, 1]), np.array([0, 2, 1])], n=3)
    assert set(top_k(fused, 2).tolist()) == {0, 2} and fused[1] < fused[0]


def test_metrics():
    rel = np.array([True, False, True, False])
    assert precision_at(rel, 2) == 0.5 and recall_at(rel, 4, 2) == 1.0
    assert ndcg_at(np.array([True, True]), 2, 2) == 1.0 and 0 < ndcg_at(rel, 4, 2) < 1
    assert overlap_at(np.array([1, 2, 3]), np.array([3, 4, 1]), 3) == 2 / 3


def test_relevance_by_cpv_prefix():
    assert is_relevant("90911200-8", ("9091",)) and not is_relevant("45233140-2", ("9091",)) and not is_relevant(None, ("9",))
    assert len({p.key for p in PROFILES}) == len(PROFILES) and all(p.it and p.en and p.cpv_prefixes for p in PROFILES)


def test_lot_text_joins_titles_only_when_informative():
    assert lot_text("LOTTO 3 - SACCHE", "FORNITURA DISPOSITIVI MEDICI") == "LOTTO 3 - SACCHE | FORNITURA DISPOSITIVI MEDICI"
    assert lot_text("PULIZIA SCUOLE", "PULIZIA SCUOLE") == "PULIZIA SCUOLE"


class FakeEmbedder:
    """Maps a few words in both languages to the same direction: a stand-in for a multilingual model."""
    name = "fake"
    VOCAB = {"puliz": 0, "clean": 0, "arred": 1, "furnitur": 1, "asfalt": 2, "road": 2, "softwar": 3}

    def encode(self, texts, kind="passage", show_progress=False):
        out = np.zeros((len(texts), 4), np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                for k, j in self.VOCAB.items():
                    if tok.startswith(k):
                        out[i, j] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def test_matcher_dense_finds_italian_titles_from_english_query():
    corpus = pd.DataFrame({"text": TITLES})
    emb = FakeEmbedder()
    m = Matcher(corpus, emb.encode(TITLES), emb)
    assert m.bm25.scores("cleaning company").max() == 0  # keyword search: no shared words with Italian titles
    assert set(m.rank("cleaning company", "dense", k=2).tolist()) == {0, 4}
    assert m.rank("pulizia presidi ospedalieri", "bm25", k=1).tolist() == [4]
    assert set(m.rank("pulizia presidi ospedalieri", "hybrid", k=2).tolist()) == {0, 4}
    mask = np.array([False, True, True, True, True])
    assert 0 not in m.rank("cleaning", "dense", k=3, mask=mask)
    assert m.explain("pulizia presidi ospedalieri", 4) == ["pulizia", "presidi", "ospedalieri"]


class FakeLLM:
    provider, model = "fake", "fake-1"

    def __init__(self):
        self.calls = 0

    def chat_json(self, prompt, schema=None, validate=None, **kw):
        self.calls += 1
        data = {"keywords_it": ["servizio di pulizia", "sanificazione"]}
        assert validate(data) is None
        return type("R", (), {"data": data, "error": None})()


def test_expand_query_is_cached(tmp_path):
    llm, cache = FakeLLM(), tmp_path / "exp.json"
    assert expand_query(llm, "Cleaning company", cache) == "servizio di pulizia sanificazione"
    assert expand_query(llm, "Cleaning company", cache) == "servizio di pulizia sanificazione"
    assert llm.calls == 1


def test_filters_never_leak_excluded_documents():
    corpus = pd.DataFrame({"text": TITLES})
    emb = FakeEmbedder()
    m = Matcher(corpus, emb.encode(TITLES), emb)
    mask = np.array([False, False, False, True, False])  # only one document allowed
    for method in ("bm25", "dense", "hybrid"):
        assert m.rank("pulizia", method, k=10, mask=mask).tolist() in ([], [3])


def test_load_corpus_samples_after_filtering():
    import duckdb

    from gare_copilot.match import load_corpus
    con = duckdb.connect()
    con.execute("""CREATE VIEW lotti AS SELECT 'C' || i AS cig, 'T' || i AS oggetto_lotto, NULL AS oggetto_gara,
                   '72000000-5' AS cod_cpv, 'X' AS descrizione_cpv, 1.0 AS importo_lotto, 'SERVIZI' AS tipo_contratto,
                   'B' AS stazione_appaltante, 'VR' AS provincia, 'VENETO' AS regione,
                   DATE '2025-01-01' AS data_pubblicazione, DATE '2025-02-01' AS data_scadenza_offerta,
                   CASE WHEN i % 10 = 0 THEN 'PROCEDURA APERTA' ELSE 'AFFIDAMENTO DIRETTO' END AS procedura
                   FROM range(5000) t(i)""")
    df = load_corpus(con, sample=300, seed=1)
    assert len(df) == 300   # 500 competitive lots exist; sampling must happen after the filter


def test_detect_lang_and_auto_routing():
    from gare_copilot.match import detect_lang
    assert detect_lang(PROFILES[0].it) == "it" and detect_lang(PROFILES[0].en) == "en"
    assert all(detect_lang(p.it) == "it" and detect_lang(p.en) == "en" for p in PROFILES)
    corpus = pd.DataFrame({"text": TITLES})
    emb = FakeEmbedder()
    m = Matcher(corpus, emb.encode(TITLES), emb)
    assert m.rank("We provide cleaning", "auto", k=2).tolist() == m.rank("We provide cleaning", "dense", k=2).tolist()


def test_every_province_has_a_region():
    from gare_copilot.geo import REGIONS, region_of
    assert len(REGIONS) == 20 and region_of("verona") == "VENETO" and region_of(None) is None


def test_detect_lang_short_questions():
    from gare_copilot.law.questions import QUESTIONS
    from gare_copilot.match.text import detect_lang
    for q in QUESTIONS:
        assert detect_lang(q.it) == "it", q.it
        assert detect_lang(q.en) == "en", q.en
    assert detect_lang("Fino a quale importo si possono affidare direttamente i lavori?") == "it"
    assert detect_lang("We provide cleaning services for offices") == "en"
