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
sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2/codi/EXP06")
)

from motor_asr_configurable import MotorASR
from monitor_recursos import MonitorRecursos
from requisits_equip import comprovar_requisits
sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2/codi/EXP05")
)

from motor_progressiu import MotorProgressiu


def main():

    parser = argparse.ArgumentParser(
        description="EXP06 - Rendiment i recursos"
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

    parser.add_argument(
        "--fils",
        type=int,
        default=None,
        help="Fils ASR. Per defecte, assignacio automatica."
    )

    parser.add_argument(
        "--aturada-manual",
        action="store_true",
        help="Permet aturar la captura prement ENTER."
    )

    args = parser.parse_args()

    if args.aturada_manual and args.font != "microfon":
        parser.error("L'aturada manual requereix el microfon")

    if not 0 <= args.solapament < args.provisional < args.finestra:
        parser.error("Solapament incorrecte")

    if args.durada <= 0:
        parser.error("Durada incorrecta")

    if args.rms < 0:
        parser.error("Llindar RMS incorrecte")

    requisits = comprovar_requisits()

    print()
    print("=" * 65)
    print("COMPROVACIO DE REQUISITS")
    print("=" * 65)

    print(f"Estat: {requisits['estat']}")
    print(f"Sistema: {requisits['sistema']}")
    print(f"Arquitectura: {requisits['arquitectura_bits']} bits")
    print(f"Processadors accessibles: {requisits['processadors_disponibles']}")
    print(f"RAM total: {requisits['ram_total_gib']} GiB")
    print(f"RAM disponible: {requisits['ram_disponible_gib']} GiB")
    print(f"Fils recomanats: {requisits['fils_recomanats']}")

    for avis in requisits["avisos"]:
        print(f"AVIS: {avis}")

    for error in requisits["errors"]:
        print(f"ERROR: {error}")

    if not requisits["compatible"]:
        print("Execucio cancel·lada: equip incompatible.")
        sys.exit(1)

    confirmacio_usuari = False

    if requisits["requereix_confirmacio"]:

        print()
        print("AVIS: RENDIMENT NO GARANTIT")

        for motiu in requisits["incompliments_minims"]:
            print(f" - {motiu}")

        print()
        print("L'equip no compleix tots els requisits minims.")
        print("No es garanteix una transcripcio fluida en temps real.")
        print("Es poden produir retards o saturacio de recursos.")
        print("Pots continuar sota la teva responsabilitat.")

        try:
            resposta = input(
                "Vols continuar igualment? [s/N]: "
            ).strip().lower()

        except (EOFError, KeyboardInterrupt):
            resposta = ""

        if resposta not in ("s", "si", "sí"):
            print("Execucio cancel·lada per l'usuari.")
            sys.exit(0)

        confirmacio_usuari = True

        print("Execucio autoritzada amb avisos.")

    if args.fils is not None:
        if not 1 <= args.fils <= requisits["processadors_disponibles"]:
            parser.error("Nombre de fils superior als disponibles o incorrecte")

    if confirmacio_usuari:
        print("OK: execucio autoritzada amb rendiment no garantit")
    else:
        print("OK: equip compatible")
    print("=" * 65)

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
        llindar_rms=args.rms,
        n_threads=args.fils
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
        / "PrototipASR_V2/resultats/EXP06"
        / f"{identificador}_{args.font}_P{args.provisional:02d}_W{args.finestra:02d}_T{motor_asr.n_threads:02d}"
    )

    sortida.mkdir(
        parents=True,
        exist_ok=False
    )

    configuracio = vars(args).copy()
    configuracio["requisits_equip"] = requisits
    configuracio["confirmacio_rendiment_no_garantit"] = confirmacio_usuari

    configuracio["fils_assignats"] = motor_asr.n_threads
    configuracio["mode_fils"] = (
        "automatic" if args.fils is None else "manual"
    )
    configuracio["maquinari"] = (
        MonitorRecursos().caracteristiques()
    )
    configuracio["interval_monitoratge_s"] = 1.0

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
    print("EXP06 - RENDIMENT I RECURSOS")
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

    mesures_recursos = []
    errors_monitor = []
    aturar_monitor = threading.Event()

    def monitorar():

        try:

            monitor = MonitorRecursos()

            while not aturar_monitor.wait(1.0):

                fila = monitor.mesurar()
                fila["fils_asr_assignats"] = motor_asr.n_threads
                mesures_recursos.append(fila)

        except Exception as exc:

            errors_monitor.append(str(exc))

    fil_monitor = threading.Thread(
        target=monitorar,
        name="monitor_recursos"
    )

    print(f"Fils ASR assignats: {motor_asr.n_threads}")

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

                if args.aturada_manual:

                    def esperar_aturada():

                        try:

                            input(
                                "\nPrem ENTER per aturar la captura.\n"
                            )

                        except (EOFError, KeyboardInterrupt):
                            return

                        if not aturar.is_set():

                            print(
                                "\nAturada sol·licitada. "
                                "Finalitzant fragments pendents...",
                                flush=True
                            )

                            motor.aturar_captura()

                    threading.Thread(
                        target=esperar_aturada,
                        name="aturada_manual",
                        daemon=True
                    ).start()

                try:

                    return executar_font(
                        rebre_bloc,
                        aturar
                    )

                finally:

                    temporitzador.cancel()

            font.executar = captura_temporitzada

        fil_monitor.start()

        resum = motor.executar(emetre)

    finally:

        if temporitzador is not None:
            temporitzador.cancel()

        aturar_monitor.set()

        if fil_monitor.ident is not None:
            fil_monitor.join()

        if mesures_recursos:

            with open(
                sortida / "recursos.csv",
                "x",
                encoding="utf-8-sig",
                newline=""
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=list(mesures_recursos[0].keys())
                )

                writer.writeheader()
                writer.writerows(mesures_recursos)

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

    resum["fils_asr_assignats"] = motor_asr.n_threads
    resum["mesures_recursos"] = len(mesures_recursos)
    resum["errors_monitor"] = errors_monitor

    for metrica in (
        "cpu_total_percent",
        "cpu_proces_percent",
        "ram_proces_mib",
        "ram_disponible_gib",
        "ram_total_percent",
        "fils_proces"
    ):

        valors = [
            fila[metrica]
            for fila in mesures_recursos
        ]

        resum[f"{metrica}_mitjana"] = (
            sum(valors) / len(valors)
            if valors else None
        )

        resum[f"{metrica}_maxim"] = (
            max(valors) if valors else None
        )

        resum[f"{metrica}_minim"] = (
            min(valors) if valors else None
        )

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

    if resum["errors"] or resum["incidencies"] or errors_monitor or not mesures_recursos:

        print("AVIS: sessio amb incidencies")
        sys.exit(1)

    if durada_audio == 0:

        print("ERROR: no s'ha rebut audio")
        sys.exit(1)

    print("OK: sessio finalitzada sense incidencies registrades")


if __name__ == "__main__":

    main()





