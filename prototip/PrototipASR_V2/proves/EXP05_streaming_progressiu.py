import sys
import argparse
import threading
import csv
import json

from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2/codi/PS01")
)

from font_audio import FontFitxer, FontMicrofon
from motor_asr import MotorASR
sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2/codi/EXP05")
)

from motor_progressiu import MotorProgressiu


def main():

    parser = argparse.ArgumentParser(
        description="EXP05 - Streaming progressiu"
    )

    parser.add_argument(
        "--font",
        choices=["fitxer", "microfon"],
        required=True
    )

    parser.add_argument(
        "--fitxer",
        type=Path
    )

    parser.add_argument(
        "--finestra",
        type=int,
        choices=[10, 20, 25],
        default=20
    )

    parser.add_argument(
        "--solapament",
        type=float,
        default=1
    )

    parser.add_argument(
        "--durada",
        type=float,
        default=120
    )

    parser.add_argument(
        "--rms",
        type=float,
        default=0.008
    )

    parser.add_argument(
        "--dispositiu",
        type=int,
        default=None
    )

    parser.add_argument(
        "--provisional",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if not 0 <= args.solapament < args.provisional < args.finestra:
        parser.error("Solapament incorrecte")

    if args.durada <= 0:
        parser.error("Durada incorrecta")

    if args.rms < 0:
        parser.error("Llindar RMS incorrecte")

    if args.font == "fitxer":

        if args.fitxer is None:
            parser.error("Cal indicar --fitxer")

        if not args.fitxer.is_file():
            parser.error("El fitxer no existeix")

        font = FontFitxer(
            ruta=args.fitxer,
            frequencia=16000,
            mida_bloc=1600,
            temps_real=True
        )

    else:

        font = FontMicrofon(
            frequencia=16000,
            mida_bloc=1600,
            dispositiu=args.dispositiu
        )

    motor_asr = MotorASR(
        llindar_rms=args.rms
    )

    motor = MotorProgressiu(
        font=font,
        motor_asr=motor_asr,
        durada_provisional=args.provisional,
        durada_finestra=args.finestra,
        solapament=args.solapament
    )

    identificador = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    sortida = (
        ROOT
        / "PrototipASR_V2/resultats/EXP05"
        / f"{identificador}_{args.font}_P{args.provisional:02d}_W{args.finestra:02d}"
    )

    sortida.mkdir(
        parents=True,
        exist_ok=False
    )

    configuracio = vars(args).copy()

    if configuracio["fitxer"] is not None:

        configuracio["fitxer"] = str(
            args.fitxer.resolve()
        )

    with open(
        sortida / "configuracio.json",
        "x",
        encoding="utf-8"
    ) as f:

        json.dump(
            configuracio,
            f,
            ensure_ascii=False,
            indent=2
        )

    resultats = []

    print()
    print("=" * 65)
    print("EXP05 - STREAMING PROGRESSIU")
    print("=" * 65)
    print(f"Font: {args.font}")
    print(f"Provisional: {args.provisional} s")
    print(f"Finestra consolidada: {args.finestra} s")
    print(f"Solapament: {args.solapament} s")
    print(f"Llindar RMS: {args.rms}")
    print(f"Resultats: {sortida}")
    print("No es desara cap gravacio d'audio.")
    print("Les transcripcions es desaran al disc.")
    print("=" * 65)

    def emetre(resultat):

        asr = resultat.asr

        fila = asdict(asr)

        fila.update({
            "espera_cua_s": resultat.espera_cua_s,
            "latencia_fragment_s": resultat.latencia_fragment_s,
            "instant_emissio": resultat.instant_emissio,
            "pendents": resultat.pendents,
            "tipus": resultat.tipus,
            "final": resultat.final,
            "text_consolidat": resultat.text_consolidat,
            "text_provisional": resultat.text_provisional,
            "text_visible": resultat.text_visible
        })

        resultats.append(fila)

        print()
        print("-" * 65)

        print(
            f"{resultat.tipus.upper()} {asr.numero} | "
            f"{asr.inici_s:.2f} - {asr.final_s:.2f} s"
        )

        print(
            f"Estat: {asr.estat} | "
            f"RMS: {asr.rms:.5f}"
        )

        print(
            f"Inferencia: "
            f"{asr.temps_inferencia_s:.3f} s"
        )

        print(
            f"Espera cua: "
            f"{resultat.espera_cua_s:.3f} s"
        )

        print(
            f"Latencia fragment: "
            f"{resultat.latencia_fragment_s:.3f} s"
        )

        print(
            f"Fragments pendents: "
            f"{resultat.pendents}"
        )

        print(f"TEXT ASR: {asr.text}")

        if resultat.tipus == "provisional":

            print(
                f"TEXT PROVISIONAL: {resultat.text_provisional}",
                flush=True
            )

        else:

            print(
                f"TEXT CONSOLIDAT: {resultat.text_consolidat}",
                flush=True
            )

        if asr.error:
            print(f"ERROR: {asr.error}")

    temporitzador = None
    resum = None

    try:

        if args.font == "microfon":

            executar_font = font.executar

            def captura_temporitzada(rebre_bloc, aturar):

                nonlocal temporitzador

                print()
                print(
                    f"Captura prevista: {args.durada} s",
                    flush=True
                )

                temporitzador = threading.Timer(
                    args.durada,
                    aturar.set
                )

                temporitzador.start()

                try:

                    return executar_font(
                        rebre_bloc,
                        aturar
                    )

                finally:

                    temporitzador.cancel()

            font.executar = captura_temporitzada

        resum = motor.executar(emetre)

    finally:

        if temporitzador is not None:
            temporitzador.cancel()

        if resultats:

            with open(
                sortida / "fragments.csv",
                "x",
                encoding="utf-8-sig",
                newline=""
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=list(resultats[0].keys())
                )

                writer.writeheader()
                writer.writerows(resultats)

    if resum is None:
        raise RuntimeError("Sessio no finalitzada")

    durada_audio = resum["mostres_rebudes"] / 16000

    temps_inferencia = sum(
        r["temps_inferencia_s"]
        for r in resultats
    )

    resum["durada_audio_s"] = durada_audio

    for tipus in ("provisional", "consolidat"):

        files = [
            r for r in resultats
            if r["tipus"] == tipus
        ]

        temps = sum(
            r["temps_inferencia_s"]
            for r in files
        )

        resum[f"temps_inferencia_{tipus}_s"] = temps

        resum[f"rtf_{tipus}"] = (
            temps / durada_audio
            if durada_audio > 0 else None
        )

        resum[f"latencia_mitjana_{tipus}_s"] = (
            sum(
                r["latencia_fragment_s"]
                for r in files
            ) / len(files)
            if files else None
        )

    primer_text = resum["primer_text_s"]

    resum["primer_text_s_sense_carrega"] = (
        primer_text - motor_asr.temps_carrega_s
        if primer_text is not None else None
    )

    intervals = resum["intervals_actualitzacio_s"]

    resum["interval_mitja_actualitzacio_s"] = (
        sum(intervals) / len(intervals)
        if intervals else None
    )

    resum["interval_maxim_actualitzacio_s"] = (
        max(intervals)
        if intervals else None
    )

    resum["temps_carrega_model_s"] = (
        motor_asr.temps_carrega_s
    )

    resum["temps_inferencia_total_s"] = (
        temps_inferencia
    )

    resum["rtf_inferencia"] = (
        temps_inferencia / durada_audio
        if durada_audio > 0 else None
    )

    resum["latencia_mitjana_s"] = (
        sum(
            r["latencia_fragment_s"]
            for r in resultats
        ) / len(resultats)
        if resultats else None
    )

    resum["latencia_maxima_s"] = (
        max(
            r["latencia_fragment_s"]
            for r in resultats
        )
        if resultats else None
    )

    resum["espera_cua_maxima_s"] = (
        max(
            r["espera_cua_s"]
            for r in resultats
        )
        if resultats else None
    )

    with open(
        sortida / "resum.json",
        "x",
        encoding="utf-8"
    ) as f:

        json.dump(
            resum,
            f,
            ensure_ascii=False,
            indent=2
        )

    with open(
        sortida / "transcripcio.txt",
        "x",
        encoding="utf-8"
    ) as f:

        f.write(resum["text"])

    print()
    print("=" * 65)
    print("RESULTATS FINALS")
    print("=" * 65)

    for clau, valor in resum.items():

        if clau != "text":
            print(f"{clau}: {valor}")

    print()
    print("TRANSCRIPCIO ACUMULADA")
    print("-" * 65)
    print(resum["text"])

    print()
    print(f"Resultats desats a: {sortida}")

    if resum["errors"] or resum["incidencies"]:

        print("AVIS: sessio amb incidencies")
        sys.exit(1)

    if durada_audio == 0:

        print("ERROR: no s'ha rebut audio")
        sys.exit(1)

    print("OK: sessio finalitzada sense incidencies registrades")


if __name__ == "__main__":

    main()

