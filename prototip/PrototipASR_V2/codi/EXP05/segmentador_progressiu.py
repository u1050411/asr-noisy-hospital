from dataclasses import dataclass

import numpy as np


@dataclass
class FragmentProgressiu:
    numero: int
    inici_mostra: int
    audio: np.ndarray
    frequencia: int
    tipus: str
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


class SegmentadorProgressiu:

    def __init__(
        self,
        frequencia=16000,
        durada_provisional=10,
        durada_finestra=20,
        solapament=1
    ):
        if frequencia <= 0:
            raise ValueError("Frequencia incorrecta")

        if not 0 <= solapament < durada_provisional < durada_finestra <= 30:
            raise ValueError("Durades incorrectes")

        self.frequencia = frequencia

        self.mida_provisional = round(
            frequencia * durada_provisional
        )
        self.mida_finestra = round(
            frequencia * durada_finestra
        )
        self.mida_solapament = round(
            frequencia * solapament
        )

        if not (
            0 <= self.mida_solapament
            < self.mida_provisional
            < self.mida_finestra
        ):
            raise ValueError("Mides incorrectes")

        self.mida_pas = (
            self.mida_finestra - self.mida_solapament
        )

        self.buffer = np.empty(
            self.mida_finestra, dtype=np.float32
        )

        self.ocupacio = 0
        self.inici_buffer = 0
        self.total_rebudes = 0
        self.ultim_final = 0
        self.numero = 1
        self.provisional_emes = False
        self.tancat = False

    def _crear_fragment(self, tipus, final=False):

        fragment = FragmentProgressiu(
            numero=self.numero,
            inici_mostra=self.inici_buffer,
            audio=self.buffer[:self.ocupacio].copy(),
            frequencia=self.frequencia,
            tipus=tipus,
            final=final
        )

        if tipus == "consolidat":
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

            if self.provisional_emes:
                objectiu = self.mida_finestra
            else:
                objectiu = self.mida_provisional

            quantitat = min(
                objectiu - self.ocupacio,
                len(audio) - posicio
            )

            self.buffer[
                self.ocupacio:self.ocupacio + quantitat
            ] = audio[posicio:posicio + quantitat]

            self.ocupacio += quantitat
            self.total_rebudes += quantitat
            posicio += quantitat

            if (
                not self.provisional_emes
                and self.ocupacio == self.mida_provisional
            ):
                fragments.append(
                    self._crear_fragment("provisional")
                )

                self.provisional_emes = True

            if self.ocupacio == self.mida_finestra:

                fragments.append(
                    self._crear_fragment("consolidat")
                )

                if self.mida_solapament:
                    self.buffer[:self.mida_solapament] = (
                        self.buffer[self.mida_pas:].copy()
                    )

                self.inici_buffer += self.mida_pas
                self.ocupacio = self.mida_solapament
                self.numero += 1
                self.provisional_emes = False

        return fragments

    def finalitzar(self):

        if self.tancat:
            return []

        self.tancat = True

        if (
            self.ocupacio > 0
            and self.total_rebudes > self.ultim_final
        ):
            return [
                self._crear_fragment(
                    "consolidat",
                    final=True
                )
            ]

        return []
