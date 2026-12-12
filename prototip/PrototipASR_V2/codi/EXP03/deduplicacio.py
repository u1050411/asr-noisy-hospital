import re
import unicodedata

def normalitzar(paraula):
    paraula = paraula.lower().replace("’", "'")
    paraula = "".join(
        c for c in unicodedata.normalize("NFD", paraula)
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"[^\w]", "", paraula)

def unir_fragments(text_anterior, text_nou, maxim_solapament=12):
    anterior = text_anterior.split()
    nou = text_nou.split()

    maxim = min(len(anterior), len(nou), maxim_solapament)

    for n in range(maxim, 0, -1):
        final_anterior = [normalitzar(p) for p in anterior[-n:]]
        inici_nou = [normalitzar(p) for p in nou[:n]]

        if final_anterior == inici_nou:
            return " ".join(anterior + nou[n:])

    return " ".join(anterior + nou)

if __name__ == "__main__":
    proves = [
        (
            "també sembla que tinc somnolència",
            "que tinc somnolència em calen ibuprofens"
        ),
        (
            "pacient presenta hipertensió arterial",
            "hipertensió arterial i necessita una valoració mèdica"
        ),
        (
            "batec de pericardi amb pus desconec el tractament amb",
            "desconec el tractament amb antihistamínics"
        )
    ]

    for anterior, nou in proves:
        print("Anterior:", anterior)
        print("Nou:", nou)
        print("Resultat:", unir_fragments(anterior, nou))
        print()
