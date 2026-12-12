import sys
import tempfile
import threading
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "PrototipASR_V2/codi/PS01")
)

from font_audio import FontFitxer
from segmentador_audio import SegmentadorAudio


FREQ = 16000
BLOC = 1600


def llegir(ruta, temps_real=False):

    blocs = []

    font = FontFitxer(
        ruta,
        frequencia=FREQ,
        mida_bloc=BLOC,
        temps_real=temps_real
    )

    total = font.executar(
        blocs.append,
        threading.Event()
    )

    return blocs, total


def validar(ruta_temporal):

    ruta = ruta_temporal / "mono.wav"

    audio = np.linspace(
        -0.8, 0.8, 5337, dtype=np.float32
    )

    sf.write(ruta, audio, FREQ, subtype="FLOAT")

    blocs, total = llegir(ruta)

    # PROVA 1: Integritat de les mostres

    rebut = np.concatenate(
        [bloc.audio for bloc in blocs]
    )

    assert total == len(audio)
    assert np.array_equal(rebut, audio)

    print("OK | Integritat de les mostres")

    # PROVA 2: Numeracio consecutiva

    assert [b.numero for b in blocs] == list(
        range(1, len(blocs) + 1)
    )

    print("OK | Numeracio consecutiva")

    # PROVA 3: Posicio dels blocs

    posicio = 0

    for bloc in blocs:
        assert bloc.inici_mostra == posicio
        posicio += len(bloc.audio)

    assert posicio == total

    print("OK | Posicio dels blocs")

    # PROVA 4: Ultim bloc parcial

    assert len(blocs) == 4
    assert len(blocs[-1].audio) == 537

    print("OK | Ultim bloc parcial")

    # PROVA 5: Conversio estereo a mono

    ruta_estereo = ruta_temporal / "estereo.wav"

    estereo = np.column_stack(
        (audio, audio * 0.5)
    ).astype(np.float32)

    sf.write(
        ruta_estereo,
        estereo,
        FREQ,
        subtype="FLOAT"
    )

    blocs_estereo, total_estereo = llegir(
        ruta_estereo
    )

    rebut_estereo = np.concatenate(
        [b.audio for b in blocs_estereo]
    )

    assert total_estereo == len(audio)

    assert np.array_equal(
        rebut_estereo,
        estereo.mean(axis=1)
    )

    print("OK | Conversio estereo a mono")

    # PROVA 6: Frequencia incorrecta

    ruta_incorrecta = ruta_temporal / "freq.wav"

    sf.write(
        ruta_incorrecta,
        audio,
        8000,
        subtype="FLOAT"
    )

    try:
        llegir(ruta_incorrecta)
    except ValueError as error:
        assert "Frequencia incorrecta" in str(error)
    else:
        raise AssertionError(
            "Frequencia incorrecta acceptada"
        )

    print("OK | Rebuig de frequencia incorrecta")

    # PROVA 7: Simulacio en temps real

    inici = perf_counter()

    blocs_rt, total_rt = llegir(
        ruta,
        temps_real=True
    )

    durada_real = perf_counter() - inici
    durada_audio = len(audio) / FREQ

    assert total_rt == len(audio)

    assert np.array_equal(
        np.concatenate([b.audio for b in blocs_rt]),
        audio
    )

    for bloc in blocs_rt:

        instant_esperat = (
            bloc.inici_mostra + len(bloc.audio)
        ) / FREQ

        assert (
            bloc.instant_recepcio - inici
            >= instant_esperat - 0.02
        )

    assert durada_real >= durada_audio - 0.02
    assert durada_real <= durada_audio + 0.5

    print(
        f"OK | Temps real: "
        f"{durada_real:.3f} s "
        f"(esperat: {durada_audio:.3f} s)"
    )

    # PROVA 8: Aturada anticipada

    aturar = threading.Event()
    blocs_aturada = []

    def rebre_i_aturar(bloc):

        blocs_aturada.append(bloc)

        if len(blocs_aturada) == 2:
            aturar.set()

    font = FontFitxer(
        ruta,
        frequencia=FREQ,
        mida_bloc=BLOC,
        temps_real=False
    )

    total_aturada = font.executar(
        rebre_i_aturar,
        aturar
    )

    assert len(blocs_aturada) == 2
    assert total_aturada == 3200

    assert np.array_equal(
        np.concatenate(
            [b.audio for b in blocs_aturada]
        ),
        audio[:3200]
    )

    print("OK | Aturada anticipada")

    # PROVA 9: Integracio amb el segmentador

    ruta_llarga = ruta_temporal / "llarg.wav"

    audio_llarg = np.linspace(
        -0.9,
        0.9,
        63 * FREQ,
        dtype=np.float32
    )

    sf.write(
        ruta_llarga,
        audio_llarg,
        FREQ,
        subtype="FLOAT"
    )

    segmentador = SegmentadorAudio(
        frequencia=FREQ,
        durada_finestra=20,
        solapament=1
    )

    fragments = []

    def rebre_segmentar(bloc):

        fragments.extend(
            segmentador.afegir(bloc.audio)
        )

    font = FontFitxer(
        ruta_llarga,
        frequencia=FREQ,
        mida_bloc=BLOC,
        temps_real=False
    )

    total_llarg = font.executar(
        rebre_segmentar,
        threading.Event()
    )

    fragments.extend(segmentador.finalitzar())

    assert total_llarg == len(audio_llarg)
    assert segmentador.total_rebudes == total_llarg
    assert len(fragments) == 4

    posicions = [0, 19, 38, 57]
    durades = [20, 20, 20, 6]

    for fragment, inici_s, durada_s in zip(
        fragments, posicions, durades
    ):

        inici = inici_s * FREQ
        final = inici + durada_s * FREQ

        assert fragment.inici_mostra == inici
        assert len(fragment.audio) == durada_s * FREQ

        assert np.array_equal(
            fragment.audio,
            audio_llarg[inici:final]
        )

    assert fragments[-1].final
    assert fragments[-1].final_s == 63

    print("OK | Integracio font i segmentador")


if __name__ == "__main__":

    print("PS01 - Validacio de la font de fitxer")
    print("-" * 65)

    with tempfile.TemporaryDirectory(
        prefix="PS01_"
    ) as carpeta:

        validar(Path(carpeta))

    print("-" * 65)
    print("RESULTAT: 9/9 proves correctes")
