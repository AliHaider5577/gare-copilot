"""Test questions for the procurement-code assistant, each in Italian and English.

gold: articles that contain the answer (retrieval counts a hit if any retrieved chunk is from one of them).
keys: short facts the answer must contain (numbers), any of the variants; empty = not checked automatically.
answerable=False: the code doesn't answer it; the assistant must say so (abstention test).

Every gold article and key was checked against the downloaded text (notebook 04, section 3 re-checks the keys
automatically, so a change in the law shows up as a failing check, not a silently wrong test).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Q:
    id: str
    it: str
    en: str
    gold: tuple[str, ...] = ()
    keys: tuple[str, ...] = field(default_factory=tuple)
    answerable: bool = True


QUESTIONS: list[Q] = [
    Q("garanzia_provvisoria", "Quanto deve essere la garanzia provvisoria che accompagna l'offerta?",
      "How large must the bid bond (provisional guarantee) submitted with the offer be?", ("106",), ("2",)),
    Q("garanzia_sottosoglia", "Negli affidamenti sotto soglia la stazione appaltante chiede la garanzia provvisoria?",
      "For below-threshold awards, does the contracting authority ask for a provisional guarantee?", ("53",), ("1",)),
    Q("garanzia_definitiva", "A quanto ammonta la garanzia definitiva per l'esecuzione del contratto?",
      "How much is the performance guarantee required to sign the contract?", ("117",), ("10",)),
    Q("affidamento_diretto_lavori", "Fino a quale importo si possono affidare direttamente i lavori?",
      "Up to what amount can public works be awarded directly without a tender?", ("50",), ("150.000", "150 000", "150,000", "150000")),
    Q("affidamento_diretto_servizi", "Qual è la soglia per l'affidamento diretto di servizi e forniture?",
      "What is the threshold for directly awarding services and supplies?", ("50",), ("140.000", "140 000", "140,000", "140000")),
    Q("soglie_ue", "Quali sono le soglie di rilevanza europea per gli appalti pubblici di lavori?",
      "What are the EU thresholds for public works contracts?", ("14",), ("5.382.000", "5,382,000", "5 382 000")),
    Q("rotazione", "Cosa prevede il principio di rotazione degli affidamenti?",
      "What does the rotation principle for contract awards require?", ("49",)),
    Q("soccorso_istruttorio", "Che cos'è il soccorso istruttorio e quando si applica?",
      "What is the 'soccorso istruttorio' (chance to fix missing documents) and when does it apply?", ("101",)),
    Q("avvalimento", "Un operatore può usare i requisiti di un'altra impresa per partecipare a una gara?",
      "Can a company rely on another company's qualifications to take part in a tender?", ("104",)),
    Q("subappalto", "Quali regole valgono per il subappalto?",
      "What rules apply to subcontracting?", ("119",)),
    Q("offerte_anomale", "Come vengono verificate le offerte anormalmente basse?",
      "How are abnormally low offers checked?", ("110",)),
    Q("esclusione_automatica_anomale", "Quando si applica l'esclusione automatica delle offerte anomale?",
      "When are abnormally low offers excluded automatically?", ("54",)),
    Q("criteri_aggiudicazione", "Quali sono i criteri di aggiudicazione degli appalti di lavori, servizi e forniture?",
      "What award criteria can be used for works, services and supply contracts?", ("108",)),
    Q("termine_procedura_aperta", "Qual è il termine minimo per ricevere le offerte in una procedura aperta?",
      "What is the minimum time limit for receiving offers in an open procedure?", ("71",), ("30", "trenta", "thirty")),
    Q("stand_still", "Quanto tempo deve passare tra l'aggiudicazione e la stipula del contratto?",
      "How long must the authority wait between the award and signing the contract?", ("18",), ("32", "trentadue", "thirty-two")),
    Q("revisione_prezzi", "Quando scatta la revisione dei prezzi nei contratti pubblici?",
      "When does price revision apply in public contracts?", ("60",)),
    Q("rup", "Chi è il responsabile unico del progetto e cosa fa?",
      "Who is the single project manager (RUP) and what are their duties?", ("15",)),
    Q("conflitto_interessi", "Come è definito il conflitto di interessi nelle procedure di gara?",
      "How is a conflict of interest defined in procurement procedures?", ("16",)),
    Q("accesso_atti", "Si può accedere agli atti di gara e alle offerte degli altri concorrenti?",
      "Can a bidder access the tender documents and the other bidders' offers?", ("35", "36")),
    Q("esclusione_automatica", "Quali sono le cause di esclusione automatica da una gara?",
      "What are the grounds for automatic exclusion from a tender?", ("94",)),
    Q("illecito_professionale", "Che cosa si intende per illecito professionale grave?",
      "What counts as serious professional misconduct?", ("98",)),
    Q("requisiti_speciali", "Quali requisiti di ordine speciale possono essere richiesti ai concorrenti?",
      "What special requirements (economic, technical, professional) can be asked of bidders?", ("100",)),
    Q("lotti", "Le stazioni appaltanti devono suddividere gli appalti in lotti?",
      "Must contracting authorities split contracts into lots?", ("58",)),
    Q("accordo_quadro", "Qual è la durata massima di un accordo quadro nei settori ordinari?",
      "What is the maximum duration of a framework agreement in the ordinary sectors?", ("59",), ("4", "quattro", "four")),
    Q("anticipazione", "L'appaltatore ha diritto a un'anticipazione del prezzo? Di quanto?",
      "Is the contractor entitled to an advance payment? How much?", ("125",), ("20", "venti", "twenty")),
    Q("penali", "Quali limiti valgono per le penali per ritardo nei contratti pubblici?",
      "What limits apply to late-performance penalties in public contracts?", ("126",), ("10", "dieci", "ten")),
    Q("modifica_contratti", "Quando si può modificare un contratto durante l'esecuzione?",
      "When can a contract be modified during its execution?", ("120",)),
    Q("negoziata_senza_bando", "In quali casi si può usare la procedura negoziata senza pubblicazione di un bando?",
      "When can the negotiated procedure without prior publication be used?", ("76",)),
    Q("raggruppamenti", "Come possono partecipare alle gare i raggruppamenti temporanei di imprese?",
      "How can temporary groupings of companies (consortia) take part in tenders?", ("68",)),
    Q("collaudo", "Entro quanto tempo deve essere completato il collaudo dei lavori?",
      "Within what time must the final acceptance test (collaudo) of works be completed?", ("116",), ("6", "sei", "six")),
    Q("ristorazione", "Quali regole speciali valgono per gli appalti di servizi di ristorazione?",
      "What special rules apply to catering service contracts?", ("130",)),
    Q("buoni_pasto", "Come si aggiudica il servizio sostitutivo di mensa tramite buoni pasto?",
      "How is a meal-voucher service contract awarded?", ("131",)),
    Q("principio_risultato", "Che cosa stabilisce il principio del risultato?",
      "What does the 'principle of the result' establish?", ("1",)),
    Q("fascicolo_virtuale", "Che cos'è il fascicolo virtuale dell'operatore economico?",
      "What is the economic operator's virtual file (FVOE)?", ("24",)),
    Q("somma_urgenza", "Come si procede in caso di somma urgenza?",
      "What is the procedure in cases of extreme urgency?", ("140",)),
    # --- not answerable from the code: the assistant must say so
    Q("iva", "Qual è l'aliquota IVA sui servizi di pulizia?", "What VAT rate applies to cleaning services?", answerable=False),
    Q("orari_anac", "Quali sono gli orari di apertura degli uffici ANAC?", "What are ANAC's office opening hours?", answerable=False),
    Q("vincitore", "Chi ha vinto la gara per la mensa del Comune di Verona nel 2025?",
      "Who won the City of Verona canteen tender in 2025?", answerable=False),
    Q("stipendio", "Qual è lo stipendio minimo di un ingegnere in Italia?",
      "What is the minimum salary of an engineer in Italy?", answerable=False),
]
