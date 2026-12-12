import csv
import argparse
import ctypes
import os
import time
import soundfile as sf
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOSTRES = ROOT / "mostres"
parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=["A", "B"], required=True)
args = parser.parse_args()

SORTIDA = ROOT / "PrototipASR_V2/resultats/EXP01" / args.variant
SORTIDA.mkdir(parents=True, exist_ok=True)

if any(SORTIDA.iterdir()):
    raise RuntimeError(f"La carpeta ja conte resultats: {SORTIDA}")

DLL_DIR = ROOT / "whisper.cpp/build/bin/Release"
dll_handle = os.add_dll_directory(str(DLL_DIR))

if args.variant == "A":
    ruta_dll = ROOT / "codi/whisper_bridge/whisper_bridge.dll"
else:
    ruta_dll = ROOT / "PrototipASR_V2/bridge/whisper_bridge_exp01.dll"

lib = ctypes.CDLL(str(ruta_dll))
lib.bridge_init.argtypes = [ctypes.c_char_p]
lib.bridge_init.restype = ctypes.c_void_p
lib.bridge_transcribe.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
]
lib.bridge_transcribe.restype = ctypes.c_int
lib.bridge_free.argtypes = [ctypes.c_void_p]
lib.bridge_free.restype = None

FREQ = 16000
FINESTRA = 5 * FREQ
PAS = 4 * FREQ
LLINDAR = 0.008

with (MOSTRES / "mostres.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    mostres = list(csv.DictReader(f))

model = ROOT / "model_ggml_e52/ggml-model-q5_k.bin"
print("Carregant model...", flush=True)
ctx = lib.bridge_init(os.fsencode(str(model)))
if not ctx:
    raise RuntimeError("No s'ha pogut carregar el model")

ruta_finestres = SORTIDA / "finestres.csv"
ruta_resum = SORTIDA / "resum.csv"

files = []

resum = []

completats = {fila["fitxer"] for fila in resum}
print("Mostres ja processades:", ", ".join(sorted(completats)))

try:
    for mostra in mostres:
        nom = mostra["fitxer"]

        if nom in completats:
            continue

        ruta = MOSTRES / nom

        if sf.info(str(ruta)).samplerate != FREQ:
            print(f"Ometent {nom}: no es de 16 kHz", flush=True)
            continue

        audio, freq = sf.read(
            str(ruta), dtype="float32", always_2d=True
        )

        if freq != FREQ:
            raise ValueError(
                f"{nom}: frequencia {freq} Hz; s'esperen {FREQ} Hz"
            )

        audio = np.ascontiguousarray(
            audio.mean(axis=1), dtype=np.float32
        )

        n_finestres = 0
        n_silencis = 0
        temps_total = 0.0

        for inici in range(0, len(audio), PAS):
            fragment = np.ascontiguousarray(
                audio[inici:inici + FINESTRA]
            )

            if len(fragment) == 0:
                continue

            # Evitar tornar a processar nomes el solapament final.
            if inici > 0 and len(fragment) <= FREQ:
                break

            n_finestres += 1
            rms = float(np.sqrt(
                np.mean(fragment.astype(np.float64) ** 2)
            ))

            text = ""
            temps = 0.0
            estat = "silenci" if rms < LLINDAR else "transcrit"

            if estat == "silenci":
                n_silencis += 1
            else:
                output = ctypes.create_string_buffer(8192)
                t0 = time.perf_counter()

                resultat = lib.bridge_transcribe(
                    ctx,
                    fragment.ctypes.data_as(
                        ctypes.POINTER(ctypes.c_float)
                    ),
                    len(fragment),
                    output,
                    len(output)
                )
                temps = time.perf_counter() - t0
                temps_total += temps

                if resultat != 0:
                    estat = f"error_{resultat}"
                else:
                    text = output.value.decode(
                        "utf-8", errors="replace"
                    ).strip()

            files.append({
                "fitxer": nom,
                "condicio": mostra["condicio"],
                "finestra": n_finestres,
                "inici_s": round(inici / FREQ, 2),
                "durada_s": round(len(fragment) / FREQ, 2),
                "rms": round(rms, 6),
                "estat": estat,
                "temps_s": round(temps, 3),
                "text": text,
            })

            print(
                f"{nom} | finestra {n_finestres} | "
                f"{estat} | {temps:.2f}s",
                flush=True
            )

        resum.append({
            "fitxer": nom,
            "condicio": mostra["condicio"],
            "referencia": mostra["referencia"],
            "esperat": mostra["esperat"],
            "finestres": n_finestres,
            "silencis": n_silencis,
            "temps_total_s": round(temps_total, 3),
        })

        # Guardar resultats despres de cada mostra.
        for nom_csv, dades_csv in [
            ("finestres.csv", files),
            ("resum.csv", resum),
        ]:
            with (SORTIDA / nom_csv).open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                writer = csv.DictWriter(
                    f, fieldnames=dades_csv[0].keys()
                )
                writer.writeheader()
                writer.writerows(dades_csv)

finally:
    lib.bridge_free(ctx)

for nom, dades in [
    ("finestres.csv", files),
    ("resum.csv", resum),
]:
    ruta = SORTIDA / nom
    with ruta.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=dades[0].keys()
        )
        writer.writeheader()
        writer.writerows(dades)
    print("Creat:", ruta)

print("Prova finalitzada.")






