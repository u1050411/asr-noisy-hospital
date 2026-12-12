from dataclasses import dataclass

import numpy as np


@dataclass
class FragmentAudio:
    numero: int
    inici_mostra: int
    audio: np.ndarray
    frequencia: int
    final: bool = False

    @property
    def inici_s(self):
        return self.inici_mostra / self.frequencia

    @property
    def durada_s(self):
        return len(self.audio) / self.frequencia

    @property
    def final_s(self):
        return self.inici_s + self.durada_s


class SegmentadorAudio:

    def __init__(
        self,
        frequencia=16000,
        durada_finestra=20,
        solapament=1
    ):
        if frequencia <= 0:
            raise ValueError("Frequencia incorrecta")

        if not 0 <= solapament < durada_finestra:
            raise ValueError("Solapament incorrecte")

        self.frequencia = frequencia
        self.mida_finestra = round(
            frequencia * durada_finestra
        )
        self.mida_solapament = round(
            frequencia * solapament
        )
        self.mida_pas = (
            self.mida_finestra - self.mida_solapament
        )

        if self.mida_pas <= 0:
            raise ValueError("Pas incorrecte")

        self.buffer = np.empty(
            self.mida_finestra, dtype=np.float32
        )

        self.ocupacio = 0
        self.inici_buffer = 0
        self.total_rebudes = 0
        self.ultim_final = 0
        self.numero = 0
        self.tancat = False

    def _crear_fragment(self, final=False):
        self.numero += 1

        fragment = FragmentAudio(
            numero=self.numero,
            inici_mostra=self.inici_buffer,
            audio=self.buffer[:self.ocupacio].copy(),
            frequencia=self.frequencia,
            final=final
        )

        self.ultim_final = (
            self.inici_buffer + self.ocupacio
        )

        return fragment

    def afegir(self, audio):
        if self.tancat:
            raise RuntimeError("Segmentador tancat")

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim != 1:
            raise ValueError("Cal audio mono unidimensional")

        fragments = []
        posicio = 0

        while posicio < len(audio):

            disponibles = (
                self.mida_finestra - self.ocupacio
            )

            quantitat = min(
                disponibles, len(audio) - posicio
            )

            self.buffer[
                self.ocupacio:self.ocupacio + quantitat
            ] = audio[posicio:posicio + quantitat]

            self.ocupacio += quantitat
            self.total_rebudes += quantitat
            posicio += quantitat

            if self.ocupacio == self.mida_finestra:

                fragments.append(
                    self._crear_fragment()
                )

                if self.mida_solapament:
                    self.buffer[:self.mida_solapament] = (
                        self.buffer[self.mida_pas:].copy()
                    )

                self.inici_buffer += self.mida_pas
                self.ocupacio = self.mida_solapament

        return fragments

    def finalitzar(self):
        if self.tancat:
            return []

        self.tancat = True

        if (
            self.ocupacio > 0
            and self.total_rebudes > self.ultim_final
        ):
            return [self._crear_fragment(final=True)]

        return []
