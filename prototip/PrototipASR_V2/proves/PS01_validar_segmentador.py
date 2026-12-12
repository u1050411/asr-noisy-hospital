import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "PrototipASR_V2/codi/PS01")
)

from segmentador_audio import SegmentadorAudio


FREQ = 16000


def validar(nom, durada, finestra, solapament, esperats):

    total = round(durada * FREQ)
    audio = np.arange(total, dtype=np.float32)

    segmentador = SegmentadorAudio(
        frequencia=FREQ,
        durada_finestra=finestra,
        solapament=solapament
    )

    fragments = []
    blocs = [1600, 731, 4096, 3200, 157, 8192]
    posicio = 0
    i = 0

    while posicio < total:

        mida = blocs[i % len(blocs)]

        fragments.extend(
            segmentador.afegir(
                audio[posicio:posicio + mida]
            )
        )

        posicio += mida
        i += 1

    fragments.extend(segmentador.finalitzar())

    assert len(fragments) == esperats, (
        f"{nom}: nombre incorrecte de fragments"
    )

    assert segmentador.total_rebudes == total, (
        f"{nom}: mostres rebudes incorrectes"
    )

    mida_finestra = round(finestra * FREQ)
    mida_solapament = round(solapament * FREQ)
    pas = mida_finestra - mida_solapament

    ultim_final = 0

    for j, fragment in enumerate(fragments):

        inici = fragment.inici_mostra
        final = inici + len(fragment.audio)

        inici_esperat = j * pas
        final_esperat = min(
            inici_esperat + mida_finestra, total
        )

        assert fragment.numero == j + 1
        assert inici == inici_esperat
        assert final == final_esperat
        assert fragment.frequencia == FREQ

        assert np.array_equal(
            fragment.audio,
            audio[inici:final]
        ), f"{nom}: mostres alterades"

        assert fragment.final == (
            len(fragment.audio) < mida_finestra
        )

        if j > 0:
            assert ultim_final - inici == mida_solapament

        assert final > ultim_final

        ultim_final = final

    assert ultim_final == total, (
        f"{nom}: perdua de mostres finals"
    )

    assert segmentador.finalitzar() == [], (
        f"{nom}: finalitzacio duplicada"
    )

    try:
        segmentador.afegir(
            np.zeros(1, dtype=np.float32)
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError(
            f"{nom}: segmentador tancat accepta audio"
        )

    print(
        f"OK | {nom:25s} | "
        f"{len(fragments):2d} fragments | "
        f"{total:10d} mostres"
    )


PROVES = [
    ("Audio buit",              0, 20, 1,  0),
    ("Gravacio curta",          3, 20, 1,  1),
    ("Finestra exacta",        20, 20, 1,  1),
    ("Audio residual",      20.5, 20, 1,  2),
    ("Dues finestres exactes", 39, 20, 1,  2),
    ("Gravacio continuada",    63, 20, 1,  4),
    ("Conversa llarga",       600, 20, 1, 32),
    ("Sense solapament",       45, 20, 0,  3),
    ("Finestra de 10 s",       63, 10, 1,  7),
    ("Finestra de 25 s",       63, 25, 1,  3),
]


if __name__ == "__main__":

    print("PS01 - Validacio del segmentador")
    print("-" * 75)

    for prova in PROVES:
        validar(*prova)

    print("-" * 75)
    print(f"RESULTAT: {len(PROVES)}/{len(PROVES)} proves correctes")
