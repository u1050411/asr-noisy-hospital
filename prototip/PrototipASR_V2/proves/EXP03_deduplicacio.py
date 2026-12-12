import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "PrototipASR_V2"

sys.path.insert(0, str(V2 / "codi" / "EXP03"))

from deduplicacio import unir_fragments as original
from deduplicacio_v2 import unir_fragments as experimental
from metriques_wer import calcular_wer


def llegir_csv(ruta):
    with ruta.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def escriure_csv(ruta, files):
    if not files:
        return

    with ruta.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=files[0].keys())
        writer.writeheader()
        writer.writerows(files)


def sense_deduplicacio(anterior, nou):
    return " ".join((anterior + " " + nou).split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--sortida", type=Path, required=True)
    args = parser.parse_args()

    entrada = args.entrada.resolve()
    sortida = args.sortida.resolve()

    arrel_resultats = (V2 / "resultats" / "EXP03").resolve()

    if arrel_resultats not in sortida.parents:
        raise ValueError("La sortida ha de ser dins de resultats/EXP03")

    if sortida.exists() and any(sortida.iterdir()):
        raise RuntimeError(f"La carpeta ja conte resultats: {sortida}")

    finestres = defaultdict(list)

    for fila in llegir_csv(entrada / "finestres.csv"):
        finestres[fila["fitxer"]].append(fila)

    mostres = llegir_csv(entrada / "resum.csv")

    estrategies = {
        "A_sense_deduplicacio": sense_deduplicacio,
        "B_original": original,
        "C_v2": experimental,
    }

    resultats = []
    auditoria = []

    for mostra in mostres:
        nom = mostra["fitxer"]

        fragments = sorted(
            finestres[nom],
            key=lambda f: int(f["finestra"])
        )

        if not fragments:
            raise ValueError(f"Mostra sense finestres: {nom}")

        for estrategia, unir in estrategies.items():
            text = ""
            temps_total = 0.0
            eliminades_total = 0
            final_anterior = None

            for fragment in fragments:
                if fragment["estat"] != "transcrit":
                    continue

                nou = fragment["text"].strip()

                if not nou:
                    continue

                anterior = text

                inici = float(fragment["inici_s"])
                durada = float(fragment["durada_s"])

                solapament = (
                    max(0.0, min(final_anterior - inici, durada))
                    if final_anterior is not None else 0.0
                )

                t0 = time.perf_counter()
                text = unir(anterior, nou)
                temps = time.perf_counter() - t0

                temps_total += temps

                eliminades = (
                    len(anterior.split())
                    + len(nou.split())
                    - len(text.split())
                )

                eliminades_total += eliminades

                auditoria.append({
                    "fitxer": nom,
                    "estrategia": estrategia,
                    "finestra": fragment["finestra"],
                    "inici_s": inici,
                    "durada_s": durada,
                    "solapament_s": round(solapament, 3),
                    "paraules_eliminades": eliminades,
                    "prefix_eliminat": " ".join(
                        nou.split()[:eliminades]
                    ),
                    "text_anterior": anterior,
                    "fragment_nou": nou,
                    "text_resultant": text,
                    "temps_ms": round(temps * 1000, 6),
                })

                final_anterior = inici + durada

            for tipus in ("referencia", "esperat"):
                if tipus not in mostra:
                    continue

                metriques = calcular_wer(mostra[tipus], text)

                resultats.append({
                    "fitxer": nom,
                    "condicio": mostra.get("condicio", ""),
                    "estrategia": estrategia,
                    "tipus_referencia": tipus,
                    **metriques,
                    "paraules_eliminades": eliminades_total,
                    "temps_deduplicacio_ms": round(
                        temps_total * 1000, 6
                    ),
                    "transcripcio": text,
                })

    resum = []

    for estrategia in estrategies:
        for tipus in ("referencia", "esperat"):
            files = [
                f for f in resultats
                if f["estrategia"] == estrategia
                and f["tipus_referencia"] == tipus
            ]

            if not files:
                continue

            totals = {
                camp: sum(f[camp] for f in files)
                for camp in (
                    "paraules_referencia",
                    "substitucions",
                    "omissions",
                    "insercions",
                    "errors",
                    "paraules_eliminades",
                    "temps_deduplicacio_ms",
                )
            }

            n = totals["paraules_referencia"]

            wer = 100 * totals["errors"] / n if n else None

            resum.append({
                "estrategia": estrategia,
                "tipus_referencia": tipus,
                "mostres": len(files),
                **totals,
                "wer_percent": wer,
            })

            wer_text = f"{wer:.2f}%" if wer is not None else "N/D"

            print(
                f"{estrategia:25} | {tipus:12} | "
                f"WER: {wer_text}"
            )

    sortida.mkdir(parents=True, exist_ok=True)

    escriure_csv(sortida / "resultats_detall.csv", resultats)
    escriure_csv(sortida / "auditoria_unions.csv", auditoria)
    escriure_csv(sortida / "resum_global.csv", resum)

    print(f"\nResultats desats a: {sortida}")
    print("Prova finalitzada.")


if __name__ == "__main__":
    main()
