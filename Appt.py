import os
import re
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple

import streamlit as st
import requests

# Optional OpenAI (preferred). If not installed, app still runs.
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# -----------------------------
# Helpers: text parsing
# -----------------------------
WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+(?:'[A-Za-z]+)?", re.UNICODE)

def normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())

def split_sentences(text: str) -> List[str]:
    # Simple sentence segmentation: split on . ! ? and line breaks; keep meaningful chunks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    sentences = [normalize_space(p) for p in parts if normalize_space(p)]
    # Filter out ultra-short "sentences" that are just 1-2 chars
    return [s for s in sentences if len(s) >= 3]

def extract_words(text: str) -> List[str]:
    words = WORD_RE.findall(text)
    # Lowercase but keep accents; dedupe while preserving order
    seen = set()
    out = []
    for w in words:
        w_norm = w.lower()
        if w_norm not in seen:
            seen.add(w_norm)
            out.append(w_norm)
    return out


# -----------------------------
# Translation providers
# -----------------------------
class Translator:
    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        raise NotImplementedError

class OpenAITranslator(Translator):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        if OpenAI is None:
            raise RuntimeError("openai package not installed. Add openai to requirements.txt.")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        # Very constrained prompt to reduce creativity.
        prompt = (
            f"Translate the following text from {source_lang} to {target_lang}.\n"
            f"- Keep formatting (line breaks) if present.\n"
            f"- Do NOT add commentary.\n"
            f"- Output ONLY the translation.\n\n"
            f"TEXT:\n{text}"
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return resp.choices[0].message.content.strip()

class LibreTranslateTranslator(Translator):
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        # LibreTranslate expects language codes like "es" -> "en"
        # We'll map simple names
        lang_map = {"Spanish": "es", "English": "en"}
        src = lang_map.get(source_lang, source_lang)
        tgt = lang_map.get(target_lang, target_lang)

        url = f"{self.base_url}/translate"
        r = requests.post(
            url,
            data={"q": text, "source": src, "target": tgt, "format": "text"},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["translatedText"]


def get_translator() -> Translator:
    oai_key = os.getenv("OPENAI_API_KEY", "").strip()
    lt_url = os.getenv("LIBRETRANSLATE_URL", "").strip()

    if oai_key:
        return OpenAITranslator(api_key=oai_key, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    if lt_url:
        return LibreTranslateTranslator(base_url=lt_url)

    raise RuntimeError(
        "No translation provider configured. Set OPENAI_API_KEY (recommended) "
        "or LIBRETRANSLATE_URL (your LibreTranslate server)."
    )


# -----------------------------
# Flashcard + Leitner boxes
# -----------------------------
@dataclass
class Card:
    kind: str          # "word" or "sentence"
    front: str         # Spanish
    back: str          # English translation
    box: int = 1       # Leitner box: 1,2,3
    correct: int = 0
    wrong: int = 0
    last_review_ts: float = 0.0

def make_deck(words: List[str], sentences: List[str],
              word_trans: Dict[str, str], sent_trans: Dict[str, str]) -> Dict[str, List[Card]]:
    word_cards = [Card(kind="word", front=w, back=word_trans.get(w, "")) for w in words]
    sent_cards = [Card(kind="sentence", front=s, back=sent_trans.get(s, "")) for s in sentences]
    return {"word": word_cards, "sentence": sent_cards}

def deck_to_json(deck: Dict[str, List[Card]]) -> str:
    payload = {k: [asdict(c) for c in v] for k, v in deck.items()}
    return json.dumps(payload, ensure_ascii=False, indent=2)

def deck_from_json(s: str) -> Dict[str, List[Card]]:
    raw = json.loads(s)
    out: Dict[str, List[Card]] = {"word": [], "sentence": []}
    for kind in ["word", "sentence"]:
        for c in raw.get(kind, []):
            out[kind].append(Card(**c))
    return out

def pick_due_cards(cards: List[Card], max_n: int = 20) -> List[Card]:
    """
    Simple scheduling:
    - Box 1: always due
    - Box 2: due if last_review > 8 hours ago
    - Box 3: due if last_review > 24 hours ago
    """
    now = time.time()
    due = []
    for c in cards:
        if c.box == 1:
            due.append(c)
        elif c.box == 2 and (now - c.last_review_ts) > 8 * 3600:
            due.append(c)
        elif c.box == 3 and (now - c.last_review_ts) > 24 * 3600:
            due.append(c)
    # Prioritize lower boxes first
    due.sort(key=lambda x: (x.box, x.last_review_ts))
    return due[:max_n]

def grade_card(card: Card, was_correct: bool):
    card.last_review_ts = time.time()
    if was_correct:
        card.correct += 1
        card.box = min(3, card.box + 1)
    else:
        card.wrong += 1
        card.box = 1


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Spanish Paste → Translation → Flashcards", layout="wide")
st.title("Spanish Learner: Paste lyrics/dialogue → translate → word + sentence flashcards")

with st.sidebar:
    st.header("Settings")
    source_lang = st.selectbox("Source language", ["Spanish"], index=0)
    target_lang = st.selectbox("Target language", ["English"], index=0)

    st.caption("Translation provider")
    has_oai = bool(os.getenv("OPENAI_API_KEY", "").strip())
    has_lt = bool(os.getenv("LIBRETRANSLATE_URL", "").strip())
    st.write(f"- OpenAI API: {'✅' if has_oai else '❌'}")
    st.write(f"- LibreTranslate URL: {'✅' if has_lt else '❌'}")

    st.divider()
    st.subheader("Deck persistence")
    uploaded = st.file_uploader("Import deck (JSON)", type=["json"])
    if uploaded is not None:
        try:
            data = uploaded.read().decode("utf-8")
            st.session_state.deck = deck_from_json(data)
            st.success("Deck imported.")
        except Exception as e:
            st.error(f"Import failed: {e}")

    if "deck" in st.session_state:
        st.download_button(
            "Export deck (JSON)",
            data=deck_to_json(st.session_state.deck),
            file_name="spanish_deck.json",
            mime="application/json",
        )

tab1, tab2, tab3 = st.tabs(["1) Paste & Build", "2) Review Words", "3) Review Sentences"])

with tab1:
    colA, colB = st.columns(2, gap="large")

    with colA:
        st.subheader("Paste Spanish text")
        text_in = st.text_area(
            "Lyrics, dialogue, subtitles, etc.",
            height=260,
            placeholder="Pega aquí letras o frases en español…",
        )

        max_words = st.slider("Max unique words", 20, 250, 80, step=10)
        max_sents = st.slider("Max sentences/statements", 5, 80, 20, step=5)

        build = st.button("Translate & Build Flashcards", type="primary", use_container_width=True)

    with colB:
        st.subheader("Preview extraction")
        if text_in.strip():
            sents = split_sentences(text_in)[:max_sents]
            words = extract_words(text_in)[:max_words]

            st.markdown("**Sentences/statements (Tier 2):**")
            st.write(sents)

            st.markdown("**Words (Tier 1):**")
            st.write(words)
        else:
            st.info("Paste something to see sentence/word extraction.")

    if build:
        if not text_in.strip():
            st.warning("Paste some Spanish text first.")
        else:
            try:
                translator = get_translator()
            except Exception as e:
                st.error(str(e))
                st.stop()

            sentences = split_sentences(text_in)[:max_sents]
            words = extract_words(text_in)[:max_words]

            with st.spinner("Translating sentences..."):
                # Translate sentence-by-sentence to preserve pairing
                sent_trans: Dict[str, str] = {}
                for s in sentences:
                    sent_trans[s] = translator.translate(s, source_lang, target_lang)

            with st.spinner("Translating words..."):
                word_trans: Dict[str, str] = {}
                for w in words:
                    # Single words can be ambiguous; still useful for flashcards
                    word_trans[w] = translator.translate(w, source_lang, target_lang)

            deck = make_deck(words, sentences, word_trans, sent_trans)
            st.session_state.deck = deck
            st.success("Deck built! Go to Review tabs.")

            st.divider()
            st.subheader("Translation preview")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Original (Spanish)**")
                st.write(text_in)
            with c2:
                st.markdown("**Full translation (English)**")
                # Translate full block too (nice to have)
                try:
                    full_trans = translator.translate(text_in, source_lang, target_lang)
                    st.write(full_trans)
                except Exception:
                    st.write("(Could not translate full block; cards were created from per-item translations.)")


def review_ui(kind: str):
    if "deck" not in st.session_state:
        st.info("No deck yet. Go to **Paste & Build** first.")
        return

    cards: List[Card] = st.session_state.deck[kind]
    if not cards:
        st.warning(f"No {kind} cards found in deck.")
        return

    st.subheader(f"Review: {kind.title()} cards")

    # Stats
    box_counts = {1: 0, 2: 0, 3: 0}
    for c in cards:
        box_counts[c.box] += 1

    st.write(f"Boxes → 1: {box_counts[1]} | 2: {box_counts[2]} | 3: {box_counts[3]}")

    due = pick_due_cards(cards, max_n=25)
    if not due:
        st.success("Nothing due right now. Nice.")
        return

    # Choose one card at a time
    if f"idx_{kind}" not in st.session_state:
        st.session_state[f"idx_{kind}"] = 0

    idx = st.session_state[f"idx_{kind}"]
    idx = min(idx, len(due) - 1)
    card = due[idx]

    st.markdown("### Front (Spanish)")
    st.markdown(f"**{card.front}**")

    with st.expander("Show answer (English)"):
        st.markdown(f"**{card.back}**")

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("✅ I got it", use_container_width=True):
            grade_card(card, True)
            st.session_state[f"idx_{kind}"] = (idx + 1) % max(1, len(due))
            st.rerun()
    with col2:
        if st.button("❌ I missed it", use_container_width=True):
            grade_card(card, False)
            st.session_state[f"idx_{kind}"] = (idx + 1) % max(1, len(due))
            st.rerun()
    with col3:
        if st.button("Skip", use_container_width=True):
            st.session_state[f"idx_{kind}"] = (idx + 1) % max(1, len(due))
            st.rerun()

    st.caption(f"Card stats → box {card.box} | ✅ {card.correct} | ❌ {card.wrong}")

    st.divider()
    st.markdown("#### Manage deck")
    if st.button(f"Reset all {kind} cards to Box 1"):
        for c in cards:
            c.box = 1
            c.last_review_ts = 0.0
        st.success("Reset complete.")
        st.rerun()

with tab2:
    review_ui("word")

with tab3:
    review_ui("sentence")
