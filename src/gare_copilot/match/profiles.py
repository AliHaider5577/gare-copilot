"""Test company profiles, each written in Italian and in English, with the CPV codes that define "relevant".

How we get labels without hand-labelling thousands of tenders:
every lot has a CPV code chosen by the buyer (the EU vocabulary of what is bought). For each profile we write down
which CPV prefixes a company like that would bid on. A lot is RELEVANT if its CPV starts with one of them.
The matchers never see the CPV code, only the title text, so they can't cheat.

Limits (say these in an interview): buyers sometimes pick a wrong or too-generic CPV, so the labels are noisy;
and a lot can be relevant without the "right" CPV. The labels are good for COMPARING methods, not for claiming an
exact precision. Notebook 02 looks at the false positives by hand to see how much of the error is label noise.

Lesson from the first run: the "electrical" profile listed only installation codes (45 31...), so 7 of its 10
"wrong" results were in fact street-lighting and electrical MAINTENANCE (CPV 50232, 50711). The search was right;
the label definition was wrong. Same for "security": armed guarding of buildings is often coded 98341 (not 7971),
and CCTV systems 32235. Fixed below, and recorded in LEARNING.md.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    key: str
    it: str
    en: str
    cpv_prefixes: tuple[str, ...]


PROFILES: list[Profile] = [
    Profile("software",
            "Sviluppiamo software su misura, portali web e app per enti pubblici e offriamo assistenza e manutenzione dei sistemi informatici.",
            "We build custom software, web portals and apps for public bodies and provide IT support and maintenance.",
            ("72", "48")),
    Profile("cleaning",
            "Impresa di pulizie: pulizia e sanificazione di uffici, scuole e ospedali.",
            "Cleaning company: cleaning and sanitising offices, schools and hospitals.",
            ("9091", "9092")),
    Profile("catering",
            "Ristorazione collettiva: pasti per mense scolastiche, aziendali e ospedaliere.",
            "Contract catering: meals for school, company and hospital canteens.",
            ("555", "5532")),
    Profile("roads",
            "Impresa edile stradale: asfaltatura, rifacimento e manutenzione di strade e marciapiedi.",
            "Road construction firm: asphalt paving, resurfacing and maintenance of roads and pavements.",
            ("45233",)),
    Profile("medical_devices",
            "Distribuiamo dispositivi medici e materiale sanitario per ospedali e aziende sanitarie.",
            "We distribute medical devices and healthcare supplies to hospitals and health authorities.",
            ("331",)),
    Profile("electrical",
            "Installazione e manutenzione di impianti elettrici e illuminazione pubblica.",
            "Installation and maintenance of electrical systems and public street lighting.",
            ("4531", "34993", "3152", "50232", "50711")),   # 50232/50711: maintenance of lighting / electrical systems
    Profile("engineering",
            "Studio di architettura e ingegneria: progettazione, direzione lavori e collaudi di opere pubbliche.",
            "Architecture and engineering firm: design, site supervision and testing of public works.",
            ("712", "713")),
    Profile("insurance",
            "Broker e compagnia assicurativa: polizze RC, incendio, infortuni e kasko per enti pubblici.",
            "Insurance broker and insurer: liability, fire, accident and vehicle policies for public bodies.",
            ("665",)),
    Profile("waste",
            "Raccolta, trasporto e smaltimento di rifiuti urbani e differenziata.",
            "Collection, transport and disposal of municipal waste and recycling.",
            ("905",)),
    Profile("pharma",
            "Azienda farmaceutica: fornitura di farmaci e medicinali a ospedali e ASL.",
            "Pharmaceutical company: supply of medicines and drugs to hospitals and local health authorities.",
            ("336",)),
    Profile("furniture",
            "Produciamo arredi per uffici e scuole: scrivanie, sedie, armadi e banchi.",
            "We make furniture for offices and schools: desks, chairs, cabinets and classroom benches.",
            ("391",)),
    Profile("security",
            "Vigilanza armata, portierato e sistemi di videosorveglianza.",
            "Armed guarding, reception and concierge services, and CCTV surveillance systems.",
            ("7971", "35125", "98341", "32235")),   # 98341: building guarding / porters; 32235: CCTV systems
]


def is_relevant(cpv: str | None, prefixes: tuple[str, ...]) -> bool:
    return bool(cpv) and any(cpv.startswith(p) for p in prefixes)
