import sys
import queue
import threading

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from segmentador_audio import SegmentadorAudio


ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0,
    str(ROOT / "PrototipASR_V2/codi/EXP03")
)

from deduplicacio import unir_fragments as deduplicar


@dataclass
class ResultatStreaming:

    asr: object
    text_acumulat: str
    espera_cua_s: float
    latencia_fragment_s: float
    instant_emissio: float
    pendents: int


class MotorStreaming:

    def __init__(
        self,
        font,
        motor_asr,
        durada_finestra=20,
        solapament=1,
        frequencia=16000,
        max_blocs=300,
        max_fragments=5
    ):

        self.font = font
        self.motor_asr = motor_asr

        self.segmentador = SegmentadorAudio(
            frequencia=frequencia,
            durada_finestra=durada_finestra,
            solapament=solapament
        )

        self.max_blocs = max_blocs
        self.max_fragments = max_fragments

        self.cua_blocs = queue.SimpleQueue()
        self.cua_fragments = queue.SimpleQueue()

        self.aturar = threading.Event()

        self.errors = []
        self.incidencies = []

        self.blocs_rebuts = 0
        self.mostres_rebudes = 0
        self.mostres_font = None
        self.mostres_segmentades = 0

        self.fragments_generats = 0
        self.fragments_processats = 0

        self.max_cua_blocs = 0
        self.max_cua_fragments = 0

        self.text_acumulat = ""
        self.ultim_resultat = None

        self.inici = None
        self.final = None

        self.executat = False

    def registrar_error(self, origen, error):

        self.errors.append(
            f"{origen}: {error}"
        )

        self.aturar.set()

    def rebre_bloc(self, bloc):

        self.blocs_rebuts += 1
        self.mostres_rebudes += len(bloc.audio)

        self.cua_blocs.put(bloc)

        pendents = self.cua_blocs.qsize()

        self.max_cua_blocs = max(
            self.max_cua_blocs,
            pendents
        )

        if pendents > self.max_blocs:

            if not self.aturar.is_set():

                self.registrar_error(
                    "Captura",
                    "Limit de blocs pendents superat"
                )

    def capturar(self):

        try:

            self.mostres_font = self.font.executar(
                self.rebre_bloc,
                self.aturar
            )

        except Exception as error:

            self.registrar_error(
                "Captura",
                error
            )

        finally:

            self.cua_blocs.put(None)

    def enviar_fragment(self, fragment, instant_audio):

        self.fragments_generats += 1

        self.cua_fragments.put(
            (
                fragment,
                instant_audio,
                perf_counter()
            )
        )

        pendents = self.cua_fragments.qsize()

        self.max_cua_fragments = max(
            self.max_cua_fragments,
            pendents
        )

        if pendents > self.max_fragments:

            if not self.aturar.is_set():

                self.registrar_error(
                    "Segmentacio",
                    "Limit de fragments pendents superat"
                )

    def segmentar(self):

        ultim_instant = perf_counter()
        numero_esperat = 1

        try:

            while True:

                bloc = self.cua_blocs.get()

                if bloc is None:
                    break

                if bloc.numero != numero_esperat:

                    raise RuntimeError(
                        "Discontinuitat en numeracio de blocs"
                    )

                if bloc.inici_mostra != self.mostres_segmentades:

                    raise RuntimeError(
                        "Discontinuitat en mostres"
                    )

                numero_esperat += 1

                if bloc.incidencia:

                    self.incidencies.append(
                        bloc.incidencia
                    )

                ultim_instant = bloc.instant_recepcio

                fragments = self.segmentador.afegir(
                    bloc.audio
                )

                self.mostres_segmentades += len(
                    bloc.audio
                )

                for fragment in fragments:

                    self.enviar_fragment(
                        fragment,
                        ultim_instant
                    )

            for fragment in self.segmentador.finalitzar():

                self.enviar_fragment(
                    fragment,
                    ultim_instant
                )

        except Exception as error:

            self.registrar_error(
                "Segmentacio",
                error
            )

        finally:

            self.cua_fragments.put(None)

    def integrar_text(self, resultat):

        anterior = self.ultim_resultat

        if resultat.estat == "transcrit":

            if not self.text_acumulat:

                self.text_acumulat = resultat.text

            elif (
                anterior is not None
                and anterior.estat == "transcrit"
                and resultat.numero == anterior.numero + 1
                and resultat.inici_s < anterior.final_s
            ):

                self.text_acumulat = deduplicar(
                    self.text_acumulat,
                    resultat.text
                )

            else:

                self.text_acumulat = (
                    self.text_acumulat
                    + " "
                    + resultat.text
                ).strip()

        self.ultim_resultat = resultat

    def processar(self, emetre):

        while True:

            element = self.cua_fragments.get()

            if element is None:
                break

            fragment, instant_audio, instant_cua = element

            try:

                inici_proces = perf_counter()

                resultat = self.motor_asr.transcriure(
                    fragment
                )

                self.fragments_processats += 1

                if resultat.estat == "error":

                    self.registrar_error(
                        "ASR",
                        resultat.error
                    )

                self.integrar_text(resultat)

                instant_emissio = perf_counter()

                emetre(
                    ResultatStreaming(
                        asr=resultat,
                        text_acumulat=self.text_acumulat,
                        espera_cua_s=(
                            inici_proces - instant_cua
                        ),
                        latencia_fragment_s=(
                            instant_emissio - instant_audio
                        ),
                        instant_emissio=instant_emissio,
                        pendents=self.cua_fragments.qsize()
                    )
                )

            except Exception as error:

                self.registrar_error(
                    "Processament",
                    error
                )

    def aturar_captura(self):

        self.aturar.set()

    def executar(self, emetre):

        if self.executat:

            raise RuntimeError(
                "Cal crear un nou motor per cada sessio"
            )

        self.executat = True

        fil_captura = threading.Thread(
            target=self.capturar
        )

        fil_segmentacio = threading.Thread(
            target=self.segmentar
        )

        self.inici = perf_counter()

        with self.motor_asr:

            fil_segmentacio.start()
            fil_captura.start()

            try:

                self.processar(emetre)

            finally:

                self.aturar.set()

                fil_captura.join()
                fil_segmentacio.join()

        self.final = perf_counter()

        if self.mostres_rebudes != self.mostres_segmentades:

            self.errors.append(
                "Mostres rebudes i segmentades diferents"
            )

        if (
            self.mostres_font is not None
            and self.mostres_font != self.mostres_rebudes
        ):

            self.errors.append(
                "Mostres font i captura diferents"
            )

        if self.fragments_generats != self.fragments_processats:

            self.errors.append(
                "Fragments generats i processats diferents"
            )

        return {
            "temps_total_s": self.final - self.inici,
            "blocs_rebuts": self.blocs_rebuts,
            "mostres_font": self.mostres_font,
            "mostres_rebudes": self.mostres_rebudes,
            "mostres_segmentades": self.mostres_segmentades,
            "fragments_generats": self.fragments_generats,
            "fragments_processats": self.fragments_processats,
            "max_cua_blocs": self.max_cua_blocs,
            "max_cua_fragments": self.max_cua_fragments,
            "incidencies": list(self.incidencies),
            "errors": list(self.errors),
            "text": self.text_acumulat
        }

