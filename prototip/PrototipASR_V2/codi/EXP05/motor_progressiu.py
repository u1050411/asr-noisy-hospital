import sys
import threading

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2/codi/PS01")
)

from motor_streaming import MotorStreaming, deduplicar
from segmentador_progressiu import SegmentadorProgressiu


@dataclass
class ResultatProgressiu:

    asr: object
    tipus: str
    final: bool
    text_consolidat: str
    text_provisional: str
    text_visible: str
    espera_cua_s: float
    latencia_fragment_s: float
    instant_emissio: float
    pendents: int


class MotorProgressiu(MotorStreaming):

    def __init__(
        self,
        font,
        motor_asr,
        durada_provisional=10,
        durada_finestra=20,
        solapament=1,
        frequencia=16000,
        max_blocs=300,
        max_fragments=5
    ):

        super().__init__(
            font=font,
            motor_asr=motor_asr,
            durada_finestra=durada_finestra,
            solapament=solapament,
            frequencia=frequencia,
            max_blocs=max_blocs,
            max_fragments=max_fragments
        )

        self.segmentador = SegmentadorProgressiu(
            frequencia=frequencia,
            durada_provisional=durada_provisional,
            durada_finestra=durada_finestra,
            solapament=solapament
        )

        self.condicio = threading.Condition()

        self.cua_consolidats = deque()
        self.cua_provisionals = deque()

        self.segmentacio_acabada = False

        self.provisionals_generats = 0
        self.provisionals_processats = 0
        self.provisionals_omesos = 0

        self.consolidats_generats = 0
        self.consolidats_processats = 0

        self.text_consolidat = ""
        self.text_provisional = ""
        self.text_visible = ""

        self.ultim_consolidat = None

        self.primer_text_s = None
        self.ultim_canvi_text = None
        self.intervals_actualitzacio = []

    def enviar_fragment(self, fragment, instant_audio):

        element = (
            fragment,
            instant_audio,
            perf_counter()
        )

        with self.condicio:

            self.fragments_generats += 1

            if fragment.tipus == "consolidat":

                self.consolidats_generats += 1

                pendents = deque()

                for anterior in self.cua_provisionals:

                    if anterior[0].numero <= fragment.numero:
                        self.provisionals_omesos += 1
                    else:
                        pendents.append(anterior)

                self.cua_provisionals = pendents

                self.cua_consolidats.append(element)

            else:

                self.provisionals_generats += 1

                self.cua_provisionals.append(element)

            total_pendents = (
                len(self.cua_consolidats)
                + len(self.cua_provisionals)
            )

            self.max_cua_fragments = max(
                self.max_cua_fragments,
                total_pendents
            )

            if len(self.cua_consolidats) > self.max_fragments:

                if not self.aturar.is_set():

                    self.registrar_error(
                        "Segmentacio",
                        "Limit de consolidats pendents superat"
                    )

            self.condicio.notify()

    def segmentar(self):

        try:

            super().segmentar()

        finally:

            with self.condicio:

                self.segmentacio_acabada = True

                self.condicio.notify_all()

    def obtenir_fragment(self):

        with self.condicio:

            while True:

                if self.cua_consolidats:

                    return self.cua_consolidats.popleft()

                if self.cua_provisionals:

                    return self.cua_provisionals.popleft()

                if self.segmentacio_acabada:

                    return None

                self.condicio.wait()

    def combinar_text(self, resultat):

        base = self.text_consolidat
        anterior = self.ultim_consolidat

        if resultat.estat != "transcrit":
            return base

        if not base:
            return resultat.text

        if (
            anterior is not None
            and anterior.estat == "transcrit"
            and resultat.numero == anterior.numero + 1
            and resultat.inici_s < anterior.final_s
        ):

            return deduplicar(
                base,
                resultat.text
            )

        return (
            base + " " + resultat.text
        ).strip()

    def integrar_progressiu(self, fragment, resultat):

        combinat = self.combinar_text(resultat)

        if fragment.tipus == "consolidat":

            self.text_consolidat = combinat
            self.text_provisional = ""

            self.ultim_consolidat = resultat

            self.text_visible = self.text_consolidat

        else:

            if not combinat.startswith(self.text_consolidat):

                raise RuntimeError(
                    "El provisional modifica text consolidat"
                )

            self.text_provisional = combinat[
                len(self.text_consolidat):
            ].strip()

            self.text_visible = combinat

        self.text_acumulat = self.text_consolidat

    def processar(self, emetre):

        while True:

            element = self.obtenir_fragment()

            if element is None:
                break

            fragment, instant_audio, instant_cua = element

            try:

                inici_proces = perf_counter()

                resultat = self.motor_asr.transcriure(
                    fragment
                )

                self.fragments_processats += 1

                if fragment.tipus == "consolidat":
                    self.consolidats_processats += 1
                else:
                    self.provisionals_processats += 1

                if resultat.estat == "error":

                    self.registrar_error(
                        "ASR",
                        resultat.error
                    )

                text_anterior = self.text_visible

                self.integrar_progressiu(
                    fragment,
                    resultat
                )

                instant_emissio = perf_counter()

                if self.text_visible != text_anterior:

                    if (
                        self.primer_text_s is None
                        and self.text_visible
                    ):

                        self.primer_text_s = (
                            instant_emissio - self.inici
                        )

                    if self.ultim_canvi_text is not None:

                        self.intervals_actualitzacio.append(
                            instant_emissio
                            - self.ultim_canvi_text
                        )

                    self.ultim_canvi_text = instant_emissio

                with self.condicio:

                    pendents = (
                        len(self.cua_consolidats)
                        + len(self.cua_provisionals)
                    )

                emetre(
                    ResultatProgressiu(
                        asr=resultat,
                        tipus=fragment.tipus,
                        final=fragment.final,
                        text_consolidat=self.text_consolidat,
                        text_provisional=self.text_provisional,
                        text_visible=self.text_visible,
                        espera_cua_s=(
                            inici_proces - instant_cua
                        ),
                        latencia_fragment_s=(
                            instant_emissio - instant_audio
                        ),
                        instant_emissio=instant_emissio,
                        pendents=pendents
                    )
                )

            except Exception as error:

                self.registrar_error(
                    "Processament progressiu",
                    error
                )

    def executar(self, emetre):

        resum = super().executar(emetre)

        # El motor original espera que tots els fragments
        # generats siguin processats. En mode progressiu,
        # es permet ometre inferencies provisionals.

        missatge = (
            "Fragments generats i processats diferents"
        )

        if (
            self.fragments_generats
            == self.fragments_processats
            + self.provisionals_omesos
        ):

            if missatge in self.errors:
                self.errors.remove(missatge)

        if (
            self.consolidats_generats
            != self.consolidats_processats
        ):

            self.errors.append(
                "Consolidats generats i processats diferents"
            )

        if (
            self.provisionals_generats
            != self.provisionals_processats
            + self.provisionals_omesos
        ):

            self.errors.append(
                "Recompte de provisionals inconsistent"
            )

        resum.update({
            "provisionals_generats":
                self.provisionals_generats,
            "provisionals_processats":
                self.provisionals_processats,
            "provisionals_omesos":
                self.provisionals_omesos,
            "consolidats_generats":
                self.consolidats_generats,
            "consolidats_processats":
                self.consolidats_processats,
            "primer_text_s":
                self.primer_text_s,
            "intervals_actualitzacio_s":
                list(self.intervals_actualitzacio),
            "text_consolidat":
                self.text_consolidat,
            "text_provisional":
                self.text_provisional,
            "text":
                self.text_consolidat,
            "errors":
                list(self.errors)
        })

        return resum
