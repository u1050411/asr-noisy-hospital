from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import sounddevice as sd


@dataclass
class BlocAudio:
    numero: int
    inici_mostra: int
    audio: np.ndarray
    instant_recepcio: float
    incidencia: str = ""


class FontFitxer:

    def __init__(
        self,
        ruta,
        frequencia=16000,
        mida_bloc=1600,
        temps_real=True
    ):
        self.ruta = Path(ruta)
        self.frequencia = frequencia
        self.mida_bloc = mida_bloc
        self.temps_real = temps_real

        if mida_bloc <= 0 or frequencia <= 0:
            raise ValueError("Configuracio incorrecta")

    def executar(self, rebre_bloc, aturar):

        numero = 0
        posicio = 0

        with sf.SoundFile(str(self.ruta)) as fitxer:

            if fitxer.samplerate != self.frequencia:
                raise ValueError(
                    f"Frequencia incorrecta: "
                    f"{fitxer.samplerate} Hz"
                )

            inici = perf_counter()

            while not aturar.is_set():

                audio = fitxer.read(
                    self.mida_bloc,
                    dtype="float32",
                    always_2d=True
                )

                if len(audio) == 0:
                    break

                audio = np.ascontiguousarray(
                    audio.mean(axis=1),
                    dtype=np.float32
                )

                if self.temps_real:

                    instant_previst = (
                        inici
                        + (posicio + len(audio))
                        / self.frequencia
                    )

                    espera = (
                        instant_previst - perf_counter()
                    )

                    if espera > 0:
                        if aturar.wait(espera):
                            break

                numero += 1

                rebre_bloc(
                    BlocAudio(
                        numero=numero,
                        inici_mostra=posicio,
                        audio=audio,
                        instant_recepcio=perf_counter()
                    )
                )

                posicio += len(audio)

        return posicio


class FontMicrofon:

    def __init__(
        self,
        frequencia=16000,
        mida_bloc=1600,
        dispositiu=None
    ):
        self.frequencia = frequencia
        self.mida_bloc = mida_bloc
        self.dispositiu = dispositiu

        if mida_bloc <= 0 or frequencia <= 0:
            raise ValueError("Configuracio incorrecta")

    def executar(self, rebre_bloc, aturar):

        numero = 0
        posicio = 0

        def callback(indata, frames, time_info, status):

            nonlocal numero, posicio

            numero += 1

            bloc = BlocAudio(
                numero=numero,
                inici_mostra=posicio,
                audio=indata[:, 0].copy(),
                instant_recepcio=perf_counter(),
                incidencia=str(status) if status else ""
            )

            posicio += frames

            rebre_bloc(bloc)

        with sd.InputStream(
            samplerate=self.frequencia,
            channels=1,
            dtype="float32",
            blocksize=self.mida_bloc,
            device=self.dispositiu,
            callback=callback
        ):
            while not aturar.wait(0.1):
                pass

        return posicio
