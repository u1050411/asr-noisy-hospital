"""Mètriques del benchmark: WER, CER, MTRA i BERTScore, en anglès, castellà i català."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import jiwer
from transformers import WhisperTokenizer
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

# Llistes pròpies i aproximades: el treball de referència no publica la seva.
# termes_medics.txt és l'anglesa; termes_medics_ca.txt, termes_medics_es.txt... les dels altres idiomes
TERMES_MEDICS = {'en': set(Path(__file__).with_name('termes_medics.txt').read_text(encoding='utf-8').split())}
for _fitxer in Path(__file__).parent.glob('termes_medics_*.txt'):
    TERMES_MEDICS[_fitxer.stem.split('_')[-1]] = set(_fitxer.read_text(encoding='utf-8').split())

# Normalitzador de Whisper: a més de minúscules i sense puntuació, unifica
# nombres ("ten" i "10"), ortografia britànica i americana i contraccions.
# Sense això, "10" contra "ten" compta com una paraula errònia
NORMALITZADOR = WhisperTokenizer.from_pretrained('openai/whisper-base')
# Per al castellà i el català: minúscules, sense puntuació ni símbols, accents conservats
NORMALITZADOR_BASIC = BasicTextNormalizer()


def normalitzar(text: str, idioma: str = 'en') -> str:
    """Forma canònica del text, perquè les diferències d'escriptura no comptin com a errors."""
    if not isinstance(text, str):
        return ''
    return NORMALITZADOR.normalize(text) if idioma == 'en' else NORMALITZADOR_BASIC(text).strip()


def wer(referencia: str, hipotesi: str) -> Optional[float]:
    if not referencia:
        return None
    # Si el model no ha dit res, ha errat totes les paraules
    return jiwer.wer(referencia, hipotesi) if hipotesi else 1.0


def cer(referencia: str, hipotesi: str) -> Optional[float]:
    """El mateix que el WER, però per caràcters: una lletra malament no compta com una paraula sencera."""
    if not referencia:
        return None
    return jiwer.cer(referencia, hipotesi) if hipotesi else 1.0


def errors(referencia: str, hipotesi: str) -> Tuple[int, int, int, int]:
    """Substitucions, esborrats, insercions i paraules de referència: els sumands del WER de corpus."""
    if not referencia:
        return 0, 0, 0, 0
    n = len(referencia.split())
    if not hipotesi:
        # Cap paraula dita: totes les de referència s'han perdut
        return 0, n, 0, n
    m = jiwer.process_words(referencia, hipotesi)
    return m.substitutions, m.deletions, m.insertions, n


def repeticions(text: str, n: int = 5) -> int:
    """Vegades que surt la seqüència de n paraules més repetida del text."""
    p = text.split()
    return max(Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1)).values(), default=0)


def bucle(referencia: str, hipotesi: str) -> bool:
    """Bucle de repetició: una seqüència de cinc paraules que surt tres o més vegades i que la referència no té."""
    return repeticions(hipotesi) >= 3 and repeticions(referencia) < 3


def copies_seguides(paraules: List[str], max_tros: int = 30) -> int:
    """Nombre màxim de còpies consecutives d'un mateix tros de fins a 30 paraules."""
    n, millor = len(paraules), 1
    for p in range(1, min(max_tros, n // 2) + 1):
        for i in range(n - 2 * p + 1):
            c = 1
            while i + (c + 1) * p <= n and paraules[i + c * p:i + (c + 1) * p] == paraules[i:i + p]:
                c += 1
            millor = max(millor, c)
    return millor


def fraccio_4grames_repetits(paraules: List[str]) -> float:
    """Fracció de paraules que cauen dins d'algun 4-grama que apareix més d'una vegada."""
    if len(paraules) < 4:
        return 0.0
    grams = [tuple(paraules[i:i + 4]) for i in range(len(paraules) - 3)]
    compt = Counter(grams)
    cobertes = set()
    for i, g in enumerate(grams):
        if compt[g] >= 2:
            cobertes.update(range(i, i + 4))
    return len(cobertes) / len(paraules)


def sospita_bucle(hipotesi: str) -> bool:
    """Regla del guardià (Experiment 3), sense referència: un tros repetit tres cops seguits o més de la meitat
    del text en 4-grames repetits."""
    paraules = hipotesi.split()
    return copies_seguides(paraules) >= 3 or fraccio_4grames_repetits(paraules) > 0.5


def mtra(referencia: str, hipotesi: str, idioma: str = 'en') -> Optional[float]:
    """Proporció dels termes mèdics de la referència que també surten a la transcripció (llista de l'idioma)."""
    termes = set(referencia.split()) & TERMES_MEDICS.get(idioma, TERMES_MEDICS['en'])
    if not termes:
        return None
    return len(termes & set(hipotesi.split())) / len(termes)


def bertscore(hipotesis: List[str], referencies: List[str], device: str, idioma: str = 'en') -> List[float]:
    from bert_score import score
    # En anglès, roberta-large; en els altres idiomes, el BERT multilingüe que tria bert_score
    _, _, f1 = score(hipotesis, referencies, lang=idioma, device=device, batch_size=16, verbose=False)
    return f1.tolist()
