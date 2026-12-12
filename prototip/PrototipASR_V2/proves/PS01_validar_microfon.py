import sys
import queue
import threading
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "PrototipASR_V2/codi/PS01")
)

from font_audio import FontMicrofon
from segmentador_audio import SegmentadorAudio


FREQ = 16000
BLOC = 1600
DURADA = 30
FINESTRA = 20
SOLAPAMENT = 1


def main():

    cua = queue.SimpleQueue()
    aturar = threading.Event()
    errors = []
    totals = []

    font = FontMicrofon(
        frequencia=FREQ,
        mida_bloc=BLOC,
        dispositiu=None
    )

    segmentador = SegmentadorAudio(
        frequencia=FREQ,
        durada_finestra=FINESTRA,
        solapament=SOLAPAMENT
    )

    def capturar():

        try:
            totals.append(
                font.executar(cua.put, aturar)
            )

        except Exception as error:
            errors.append(str(error))

        finally:
            cua.put(None)

    print("PS01 - Validacio del microfon")
    print("-" * 65)
    print(f"Durada prevista: {DURADA} segons")
    print("Parla amb normalitat durant la captura.")
    print("No es desara cap gravacio.")
    print("-" * 65)

    fil = threading.Thread(target=capturar)

    temporitzador = threading.Timer(
        DURADA, aturar.set
    )

    blocs = 0
    mostres = 0
    discontinuïtats = 0
    incidencies = []
    intervals = []
    fragments = []

    suma_quadrats = 0.0
    pic = 0.0

    primer_instant = None
    ultim_instant = None

    inici = perf_counter()

    fil.start()
    temporitzador.start()

    try:

        while True:

            bloc = cua.get()

            if bloc is None:
                break

            blocs += 1

            if (
                bloc.numero != blocs
                or bloc.inici_mostra != mostres
            ):
                discontinuïtats += 1

            if bloc.incidencia:
                incidencies.append(bloc.incidencia)

            if primer_instant is None:
                primer_instant = bloc.instant_recepcio

            if ultim_instant is not None:
                intervals.append(
                    bloc.instant_recepcio
                    - ultim_instant
                )

            ultim_instant = bloc.instant_recepcio

            mostres += len(bloc.audio)

            suma_quadrats += float(
                np.sum(
                    bloc.audio.astype(np.float64) ** 2
                )
            )

            pic = max(
                pic,
                float(np.max(np.abs(bloc.audio)))
            )

            fragments.extend(
                segmentador.afegir(bloc.audio)
            )

    finally:

        aturar.set()
        temporitzador.cancel()
        fil.join()

    fragments.extend(segmentador.finalitzar())

    temps_execucio = perf_counter() - inici

    if errors:
        raise RuntimeError("; ".join(errors))

    if mostres == 0:
        raise RuntimeError("No s'ha rebut audio")

    rms = np.sqrt(suma_quadrats / mostres)

    print()
    print("RESULTATS DE CAPTURA")
    print("-" * 65)

    print(f"Temps execucio: {temps_execucio:.3f} s")
    print(f"Durada audio: {mostres / FREQ:.3f} s")
    print(f"Blocs rebuts: {blocs}")
    print(f"Mostres rebudes: {mostres}")
    print(f"Mostres font: {totals[0]}")
    print(f"Mostres segmentador: {segmentador.total_rebudes}")
    print(f"Discontinuitats: {discontinuïtats}")
    print(f"Incidencies microfon: {len(incidencies)}")
    print(f"RMS global: {rms:.6f}")
    print(f"Pic absolut: {pic:.6f}")

    if intervals:

        ms = np.asarray(intervals) * 1000

        print()
        print("INTERVALS ENTRE BLOCS")

        print(f"Mitjana: {np.mean(ms):.2f} ms")
        print(f"Minim: {np.min(ms):.2f} ms")
        print(f"Maxim: {np.max(ms):.2f} ms")
        print(f"Percentil 95: {np.percentile(ms, 95):.2f} ms")

    print()
    print("FRAGMENTS GENERATS")

    for fragment in fragments:

        print(
            f"Fragment {fragment.numero} | "
            f"Inici: {fragment.inici_s:.3f} s | "
            f"Final: {fragment.final_s:.3f} s | "
            f"Durada: {fragment.durada_s:.3f} s | "
            f"Parcial final: {fragment.final}"
        )

    if incidencies:

        print()
        print("DETALL INCIDENCIES")

        for incidencia in incidencies:
            print(incidencia)

    assert mostres == totals[0]
    assert mostres == segmentador.total_rebudes
    assert discontinuïtats == 0
    assert len(fragments) > 0

    ultim_final = 0

    for fragment in fragments:

        inici_mostra = fragment.inici_mostra
        final_mostra = inici_mostra + len(fragment.audio)

        assert inici_mostra <= ultim_final
        assert final_mostra > ultim_final

        ultim_final = final_mostra

    assert ultim_final == mostres

    print("-" * 65)
    print("OK: integritat interna de la captura")

    if incidencies:
        print("AVIS: cal revisar les incidencies del microfon")
    else:
        print("OK: cap incidencia de captura notificada")


if __name__ == "__main__":
    main()
