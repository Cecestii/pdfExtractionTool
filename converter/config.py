from __future__ import annotations

import os
from dataclasses import dataclass


# ---------------- CONFIGURAZIONE PREDEFINITA ----------------
DEFAULT_LM_STUDIO_URL = os.environ.get("LM_STUDIO_URL", "http://localhost:1234/v1")
DEFAULT_API_KEY = os.environ.get("LM_STUDIO_API_KEY") or os.environ.get("OPENAI_API_KEY") or "lm-studio"
DEFAULT_MODEL_ID = os.environ.get("LM_STUDIO_MODEL", "qwen3-vl-8b-instruct")
DEFAULT_OUTPUT_DIR = "./output_markdown"
DEFAULT_DPI_RENDER = 140
DEFAULT_MAX_DIM = 1280          # Tetto massimo pixel per ridurre i visual token (~56% più veloce)
DEFAULT_WORKERS = 2             # Ottimizzato per 16GB Mac con 2 slot paralleli su LM Studio
DEFAULT_TIMEOUT = 90            # Timeout in secondi per le chiamate API verso LM Studio
DEFAULT_RETRIES = 2             # Numero massimo di tentativi automatici su errore transitorio
DEFAULT_MAX_TOKENS = 2500       # Margine ampio per formule LaTeX estese, tabelle e descrizioni
MAX_CONSECUTIVE_FAILURES = 5    # Soglia Circuit Breaker su errori consecutivi di sistema
DEFAULT_IGNORE_PATTERNS = (
    "University of Brescia",
    "TecMec",
    "Department of Mechanical and Industrial Engineering",
    "Dept. of Mechanical",
)
# ------------------------------------------------------------

# Prompt statico invariante tra tutte le pagine per massimizzare il Prefix KV Caching
SYSTEM_PROMPT = """Sei un ingegnere meccanico e un trascrittore tecnico di altissima precisione.
Il tuo compito è convertire questa pagina/slide di ingegneria meccanica in formato GitHub-Flavored Markdown pulito e rigoroso.

Regole tassative:
1. TESTO ED ELENCHI:
   - Trascrivi integralmente elenchi puntati, definizioni, titoli e paragrafi senza riassumere o omettere concetti tecnici.
2. FORMULE MATEMATICHE E PRIORITÀ VISIVA:
   - Trascrivi equazioni, variabili e parametri in LaTeX rigoroso ($...$ inline, $$...$$ a blocco). Usa simboli convenzionali (es. $\\sigma$, $\\varepsilon$, $\\tau$, $\\mu$).
   - Qualora la traccia testuale digitale di riferimento contenga simboli matematici corrotti o disallineati, dai sempre priorità assoluta a ciò che è visibile nell'immagine della slide.
3. TABELLE:
   - Ricostruiscile fedelmente in Markdown standard (| col | col |).
4. SCHEMI E FIGURE:
   - Usa ESCLUSIVAMENTE i percorsi file elencati nel messaggio utente nella sezione 'FIGURE DISPONIBILI'.
   - Per ciascuna figura presente nell'elenco e visibile nella slide, inserisci:
     ![Descrizione Tecnica Chiara](images/nome_file.png)
   - Subito sotto ciascuna figura, aggiungi un blocco di citazione (> **Dettagli tecnici figura:**) spiegando parametri visibili, quote, frecce di flusso, componenti o significato cinematico/fisico.
   - NON inventare percorsi di figure non presenti nell'elenco. Se una slide non ha figure nell'elenco, NON inserire alcun tag ![...](images/...). Se vedi diagrammi o schemi disegnati a mano/vettoriali, descrivili semplicemente nel testo.
5. PULIZIA E FORMATO:
   - Ignora completamente piè di pagina e intestazioni ripetitive di ateneo o dipartimento (es. 'Department of Mechanical and Industrial Engineering', 'University of Brescia', 'TecMec', numeri di slide isolati o loghi).
   - Restituisci ESCLUSIVAMENTE il contenuto Markdown puro, SENZA racchiudere l'intera risposta in blocchi di codice (NON usare ```markdown né ``` all'inizio o alla fine)."""


@dataclass(frozen=True)
class ConversionConfig:
    """Configurazione immutabile per una sessione di conversione PDF -> Markdown."""

    model_id: str = DEFAULT_MODEL_ID
    dpi: int = DEFAULT_DPI_RENDER
    max_dim: int = DEFAULT_MAX_DIM
    timeout: int = DEFAULT_TIMEOUT
    retries: int = DEFAULT_RETRIES
    max_tokens: int = DEFAULT_MAX_TOKENS
    output_format: str = "gfm"
    ignore_patterns: tuple[str, ...] = DEFAULT_IGNORE_PATTERNS
