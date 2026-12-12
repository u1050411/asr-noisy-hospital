from difflib import SequenceMatcher
from deduplicacio import normalitzar, unir_fragments as unir_original


def unir_fragments(text_anterior, text_nou, maxim_solapament=12):
    anterior = text_anterior.split()
    nou = text_nou.split()

    if not anterior or not nou:
        return " ".join(anterior + nou)

    maxim = min(len(anterior), len(nou), maxim_solapament)

    millor_n = 0
    millor_puntuacio = 0.0

    for n in range(3, maxim + 1):
        final = " ".join(normalitzar(p) for p in anterior[-n:])
        inici = " ".join(normalitzar(p) for p in nou[:n])

        puntuacio = SequenceMatcher(None, final, inici).ratio()

        if puntuacio >= 0.85 and puntuacio > millor_puntuacio:
            millor_n = n
            millor_puntuacio = puntuacio

    if millor_n:
        return " ".join(anterior + nou[millor_n:])

    return unir_original(text_anterior, text_nou, maxim_solapament)
