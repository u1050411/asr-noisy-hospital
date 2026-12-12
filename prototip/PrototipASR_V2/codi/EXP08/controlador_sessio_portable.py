import sys
import queue
import threading

from pathlib import Path
from time import perf_counter


if not getattr(sys, "frozen", False):

    CARPETA_CODI = Path(__file__).resolve().parent.parent

    for carpeta in ("PS01", "EXP03", "EXP06", "EXP05", "EXP07"):

        sys.path.insert(
            0,
            str(CARPETA_CODI / carpeta)
        )


from font_audio import FontMicrofon
from motor_asr_portable import MotorASR
from motor_progressiu import MotorProgressiu


class ControladorSessio:

    def __init__(self):

        self.cua_gui = queue.SimpleQueue()

        self.motor = None
        self.motor_asr = None
        self.fil = None

        self.inici_captura = None
        self.aturada_sollicitada = threading.Event()

    def emetre(self, tipus, valor=None):

        self.cua_gui.put((tipus, valor))

    def sessio_activa(self):

        return (
            self.fil is not None
            and self.fil.is_alive()
        )

    def iniciar(self, n_threads=None, dispositiu=None):

        if self.sessio_activa():
            raise RuntimeError("Ja hi ha una sessio activa")

        self.aturada_sollicitada.clear()
        self.inici_captura = None

        self.motor_asr = MotorASR(
            llindar_rms=0.008,
            n_threads=n_threads
        )

        font = FontMicrofon(
            frequencia=16000,
            mida_bloc=1600,
            dispositiu=dispositiu
        )

        executar_font = font.executar

        def captura_notificada(rebre_bloc, aturar):

            def rebre_notificat(bloc):

                rebre_bloc(bloc)

                if self.inici_captura is None:

                    self.inici_captura = perf_counter()

                    self.emetre(
                        "captura_activa",
                        self.inici_captura
                    )

            return executar_font(
                rebre_notificat,
                aturar
            )

        font.executar = captura_notificada

        self.motor = MotorProgressiu(
            font=font,
            motor_asr=self.motor_asr,
            durada_provisional=10,
            durada_finestra=20,
            solapament=1,
            frequencia=16000
        )

        self.emetre(
            "fils",
            {
                "assignats": self.motor_asr.n_threads,
                "disponibles":
                    self.motor_asr.processadors_disponibles
            }
        )

        self.emetre("carregant")

        self.fil = threading.Thread(
            target=self.executar,
            name="sessio_asr",
            daemon=False
        )

        self.fil.start()

    def executar(self):

        resum = None

        try:

            resum = self.motor.executar(
                self.emetre_resultat
            )

        except Exception as error:

            self.emetre("error", str(error))

        finally:

            self.emetre("finalitzat", resum)

    def emetre_resultat(self, resultat):

        self.emetre("resultat", resultat)

    def aturar(self):

        if not self.sessio_activa():
            return

        if self.aturada_sollicitada.is_set():
            return

        self.aturada_sollicitada.set()

        self.emetre("finalitzant")

        if self.motor is not None:
            self.motor.aturar_captura()


