import sys

from pathlib import Path
from types import SimpleNamespace
from time import perf_counter, sleep

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2/codi/EXP05")
)

from motor_progressiu import MotorProgressiu


FREQ = 16000


class FontSimulada:

    def __init__(self, durada, pausa):

        self.total = round(durada * FREQ)
        self.pausa = pausa

    def executar(self, rebre, aturar):

        posicio = 0
        numero = 1

        while posicio < self.total:

            if aturar.is_set():
                break

            mida = min(
                FREQ,
                self.total - posicio
            )

            audio = np.full(
                mida, 0.05, dtype=np.float32
            )

            rebre(
                SimpleNamespace(
                    numero=numero,
                    inici_mostra=posicio,
                    audio=audio,
                    instant_recepcio=perf_counter(),
                    incidencia=""
                )
            )

            posicio += mida
            numero += 1

            sleep(self.pausa)

        return posicio


class ASRSimulat:

    def __init__(self, retard):

        self.retard = retard

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def transcriure(self, fragment):

        sleep(self.retard)

        if fragment.tipus == "provisional":
            text = f"PROVISIONAL_{fragment.numero}"
        else:
            text = f"CONSOLIDAT_{fragment.numero}"

        return SimpleNamespace(
            numero=fragment.numero,
            inici_s=fragment.inici_s,
            final_s=fragment.final_s,
            durada_s=fragment.durada_s,
            estat="transcrit",
            text=text,
            error=""
        )


def validar(
    nom,
    durada,
    pausa_font,
    retard_asr,
    consolidats_esperats,
    mode
):

    font = FontSimulada(
        durada,
        pausa_font
    )

    asr = ASRSimulat(
        retard_asr
    )

    motor = MotorProgressiu(
        font=font,
        motor_asr=asr,
        durada_provisional=10,
        durada_finestra=20,
        solapament=1,
        max_blocs=300,
        max_fragments=20
    )

    emissions = []

    resum = motor.executar(
        emissions.append
    )

    total = round(durada * FREQ)

    assert not resum["errors"], resum["errors"]
    assert not resum["incidencies"]

    assert resum["mostres_font"] == total
    assert resum["mostres_rebudes"] == total
    assert resum["mostres_segmentades"] == total

    assert (
        resum["consolidats_generats"]
        == consolidats_esperats
    )

    assert (
        resum["consolidats_processats"]
        == consolidats_esperats
    )

    assert (
        resum["provisionals_generats"]
        == resum["provisionals_processats"]
        + resum["provisionals_omesos"]
    )

    assert (
        resum["fragments_generats"]
        == resum["fragments_processats"]
        + resum["provisionals_omesos"]
    )

    text_esperat = " ".join(
        f"CONSOLIDAT_{i}"
        for i in range(
            1, consolidats_esperats + 1
        )
    )

    assert resum["text"] == text_esperat
    assert resum["text_provisional"] == ""
    assert resum["primer_text_s"] is not None

    ultim_consolidat = ""
    numeros_consolidats = []

    for e in emissions:

        assert e.text_consolidat.startswith(
            ultim_consolidat
        )

        assert "PROVISIONAL_" not in (
            e.text_consolidat
        )

        if e.tipus == "provisional":

            assert (
                e.text_consolidat
                == ultim_consolidat
            )

            assert e.text_provisional == (
                f"PROVISIONAL_{e.asr.numero}"
            )

            assert e.text_visible == (
                e.text_consolidat
                + " "
                + e.text_provisional
            ).strip()

        else:

            assert e.text_provisional == ""

            assert (
                e.text_visible
                == e.text_consolidat
            )

            numeros_consolidats.append(
                e.asr.numero
            )

            ultim_consolidat = (
                e.text_consolidat
            )

    assert numeros_consolidats == list(
        range(1, consolidats_esperats + 1)
    )

    if mode == "normal":

        assert resum["provisionals_omesos"] == 0

        assert (
            resum["provisionals_processats"]
            == resum["provisionals_generats"]
        )

    if mode == "sobrecarga":

        assert resum["provisionals_omesos"] > 0

    if mode == "parcial":

        assert emissions[-1].tipus == "consolidat"
        assert emissions[-1].final

        assert abs(
            emissions[-1].asr.final_s - durada
        ) < 0.000001

    print(f"OK | {nom}")
    print(f"  Mostres: {total}")
    print(
        "  Provisionals generats: "
        f"{resum['provisionals_generats']}"
    )
    print(
        "  Provisionals processats: "
        f"{resum['provisionals_processats']}"
    )
    print(
        "  Provisionals omesos: "
        f"{resum['provisionals_omesos']}"
    )
    print(
        "  Consolidats processats: "
        f"{resum['consolidats_processats']}"
    )
    print(f"  Text final: {resum['text']}")
    print()


validar(
    "Funcionament normal",
    durada=58,
    pausa_font=0.02,
    retard_asr=0.001,
    consolidats_esperats=3,
    mode="normal"
)

validar(
    "Sobrecarga computacional",
    durada=115,
    pausa_font=0.001,
    retard_asr=0.15,
    consolidats_esperats=6,
    mode="sobrecarga"
)

validar(
    "Finalitzacio parcial",
    durada=33,
    pausa_font=0.02,
    retard_asr=0.001,
    consolidats_esperats=2,
    mode="parcial"
)

print("RESULTAT: 3/3 PROVES SUPERADES")
