import os
import sys
import ctypes
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil


MODE_PORTABLE = getattr(sys, "frozen", False)

if MODE_PORTABLE:

    ROOT = Path(sys.executable).resolve().parent

    MODEL_PER_DEFECTE = ROOT / "ggml-model-q5_k.bin"
    BRIDGE_PER_DEFECTE = ROOT / "whisper_bridge_exp06.dll"
    DLLS_PER_DEFECTE = ROOT

else:

    ROOT = Path(__file__).resolve().parents[3]

    MODEL_PER_DEFECTE = (
        ROOT / "model_ggml_e52/ggml-model-q5_k.bin"
    )

    BRIDGE_PER_DEFECTE = (
        ROOT / "PrototipASR_V2/bridge/whisper_bridge_exp06.dll"
    )

    DLLS_PER_DEFECTE = (
        ROOT / "whisper.cpp/build/bin/Release"
    )


@dataclass
class ResultatASR:

    numero: int
    inici_s: float
    final_s: float
    durada_s: float
    rms: float
    estat: str
    text: str
    temps_inferencia_s: float
    instant_inici: float
    instant_final: float
    error: str = ""


class MotorASR:

    def __init__(
        self,
        ruta_model=None,
        ruta_bridge=None,
        ruta_dlls=None,
        llindar_rms=0.008,
        n_threads=None
    ):

        self.ruta_model = Path(
            ruta_model or MODEL_PER_DEFECTE
        ).resolve()

        self.ruta_bridge = Path(
            ruta_bridge or BRIDGE_PER_DEFECTE
        ).resolve()

        self.ruta_dlls = Path(
            ruta_dlls or DLLS_PER_DEFECTE
        ).resolve()

        if llindar_rms < 0:
            raise ValueError("Llindar RMS incorrecte")

        self.processadors_logics = os.cpu_count() or 1

        self.processadors_disponibles = len(
            psutil.Process().cpu_affinity()
        )

        if n_threads is None:
            n_threads = max(
                1,
                int(self.processadors_disponibles * 0.75)
            )

        self.configurar_fils(n_threads)

        self.llindar_rms = llindar_rms

        self.lib = None
        self.context = None
        self.dll_handle = None
        self.temps_carrega_s = 0.0

    def configurar_fils(self, n_threads):

        if type(n_threads) is not int:
            raise ValueError("El nombre de fils ha de ser enter")

        if not 1 <= n_threads <= self.processadors_disponibles:
            raise ValueError(
                f"Nombre de fils incorrecte: {n_threads}. "
                f"Disponibles: {self.processadors_disponibles}"
            )

        self.n_threads = n_threads

    def carregar(self):

        if self.context:
            raise RuntimeError("El model ja esta carregat")

        if not self.ruta_model.is_file():
            raise FileNotFoundError(self.ruta_model)

        if not self.ruta_bridge.is_file():
            raise FileNotFoundError(self.ruta_bridge)

        if not self.ruta_dlls.is_dir():
            raise FileNotFoundError(self.ruta_dlls)

        inici = perf_counter()

        try:

            self.dll_handle = os.add_dll_directory(
                str(self.ruta_dlls)
            )

            self.lib = ctypes.CDLL(
                str(self.ruta_bridge)
            )

            self.lib.bridge_init.argtypes = [
                ctypes.c_char_p
            ]

            self.lib.bridge_init.restype = (
                ctypes.c_void_p
            )

            self.lib.bridge_transcribe.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int
            ]

            self.lib.bridge_transcribe.restype = (
                ctypes.c_int
            )

            self.lib.bridge_free.argtypes = [
                ctypes.c_void_p
            ]

            self.lib.bridge_free.restype = None

            self.context = self.lib.bridge_init(
                os.fsencode(str(self.ruta_model))
            )

            if not self.context:
                raise RuntimeError(
                    "No s'ha pogut carregar el model"
                )

            self.temps_carrega_s = (
                perf_counter() - inici
            )

        except Exception:

            self.tancar()
            raise

    def transcriure(self, fragment):

        if not self.context:
            raise RuntimeError("Model no carregat")

        if fragment.frequencia != 16000:
            raise ValueError("Cal audio a 16000 Hz")

        audio = np.ascontiguousarray(
            fragment.audio,
            dtype=np.float32
        )

        if audio.ndim != 1:
            raise ValueError("Cal audio mono")

        if len(audio) == 0:
            raise ValueError("Fragment buit")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio amb valors no finits")

        if len(audio) > 30 * 16000:
            raise ValueError("Fragment superior a 30 segons")

        rms = float(
            np.sqrt(
                np.mean(audio.astype(np.float64) ** 2)
            )
        )

        inici = perf_counter()

        estat = "transcrit"
        text = ""
        error = ""
        temps_inferencia = 0.0

        if rms < self.llindar_rms:

            estat = "silenci"

        else:

            sortida = ctypes.create_string_buffer(65536)

            inici_inferencia = perf_counter()

            codi = self.lib.bridge_transcribe(
                self.context,
                audio.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)
                ),
                len(audio),
                sortida,
                len(sortida),
                self.n_threads
            )

            temps_inferencia = (
                perf_counter() - inici_inferencia
            )

            if codi < 0:

                estat = "error"
                error = f"Error bridge: {codi}"

            else:

                text = sortida.value.decode(
                    "utf-8",
                    errors="replace"
                ).strip()

                if not text:
                    estat = "sense_text"

        final = perf_counter()

        return ResultatASR(
            numero=fragment.numero,
            inici_s=fragment.inici_s,
            final_s=fragment.final_s,
            durada_s=fragment.durada_s,
            rms=rms,
            estat=estat,
            text=text,
            temps_inferencia_s=temps_inferencia,
            instant_inici=inici,
            instant_final=final,
            error=error
        )

    def tancar(self):

        try:

            if self.context and self.lib:

                self.lib.bridge_free(self.context)

        finally:

            self.context = None
            self.lib = None

            if self.dll_handle is not None:

                self.dll_handle.close()
                self.dll_handle = None

    def __enter__(self):

        self.carregar()
        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.tancar()




