import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2" / "codi" / "EXP05")
)

from segmentador_progressiu import SegmentadorProgressiu


FREQ = 16000


def validar(
    durada,
    provisionals_esperats,
    consolidats_esperats,
    provisional=10,
    finestra=20,
    solapament=1
):

    total = round(durada * FREQ)

    audio = np.arange(
        total,
        dtype=np.float32
    )

    segmentador = SegmentadorProgressiu(
        frequencia=FREQ,
        durada_provisional=provisional,
        durada_finestra=finestra,
        solapament=solapament
    )

    fragments = []

    mides_bloc = [1600, 731, 3200, 511, 16000]

    posicio = 0
    i = 0

    while posicio < total:

        mida = mides_bloc[i % len(mides_bloc)]

        bloc = audio[posicio:posicio + mida]

        fragments.extend(
            segmentador.afegir(bloc)
        )

        posicio += len(bloc)
        i += 1

    fragments.extend(
        segmentador.finalitzar()
    )

    provisionals = [
        f for f in fragments
        if f.tipus == "provisional"
    ]

    consolidats = [
        f for f in fragments
        if f.tipus == "consolidat"
    ]

    assert len(provisionals) == provisionals_esperats
    assert len(consolidats) == consolidats_esperats

    assert segmentador.total_rebudes == total
    assert segmentador.ultim_final == total

    mida_pas = round(
        (finestra - solapament) * FREQ
    )

    mida_finestra = round(finestra * FREQ)
    mida_provisional = round(provisional * FREQ)

    for f in fragments:

        inici = f.inici_mostra
        final = inici + len(f.audio)

        assert inici == (f.numero - 1) * mida_pas
        assert final <= total
        assert len(f.audio) <= mida_finestra

        assert np.array_equal(
            f.audio,
            audio[inici:final]
        )

        if f.tipus == "provisional":
            assert len(f.audio) == mida_provisional
            assert not f.final

    per_numero = {
        f.numero: f for f in consolidats
    }

    assert len(per_numero) == len(consolidats)

    assert len({
        f.numero for f in provisionals
    }) == len(provisionals)

    for p in provisionals:

        c = per_numero[p.numero]

        assert p.inici_mostra == c.inici_mostra

        assert np.array_equal(
            p.audio,
            c.audio[:len(p.audio)]
        )

    cobertura = 0

    for c in consolidats:

        assert c.inici_mostra <= cobertura

        final = c.inici_mostra + len(c.audio)

        assert final > cobertura

        cobertura = final

        assert c.final == (
            len(c.audio) < mida_finestra
        )

    assert cobertura == total

    assert segmentador.finalitzar() == []

    try:
        segmentador.afegir(
            np.zeros(100, dtype=np.float32)
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError(
            "El segmentador accepta audio despres de tancar"
        )

    print(
        f"OK | {durada:6.1f} s | "
        f"P{provisional}/W{finestra} | "
        f"Provisionals: {len(provisionals):2d} | "
        f"Consolidats: {len(consolidats):2d} | "
        f"Mostres: {total}"
    )


casos = [
    (0, 0, 0),
    (3, 0, 1),
    (10, 1, 1),
    (15, 1, 1),
    (20, 1, 1),
    (20.5, 1, 2),
    (29, 2, 2),
    (39, 2, 2),
    (63, 3, 4),
    (600, 32, 32)
]

for cas in casos:
    validar(*cas)

# Configuracions alternatives

validar(
    63, 7, 7,
    provisional=5,
    finestra=10,
    solapament=1
)

validar(
    63, 3, 3,
    provisional=10,
    finestra=25,
    solapament=1
)

validar(
    45, 2, 3,
    provisional=10,
    finestra=20,
    solapament=0
)

print()
print("RESULTAT: 13/13 PROVES SUPERADES")
