import os
from time import perf_counter

import psutil


class MonitorRecursos:

    def __init__(self, pid=None):

        self.proces = psutil.Process(
            pid if pid is not None else os.getpid()
        )

        self.nuclis_fisics = psutil.cpu_count(
            logical=False
        )

        self.processadors_logics = (
            psutil.cpu_count(logical=True) or 1
        )

        self.inici = perf_counter()

        # Inicialitzacio dels comptadors de CPU
        psutil.cpu_percent(interval=None)
        self.proces.cpu_percent(interval=None)

    def caracteristiques(self):

        ram = psutil.virtual_memory()

        return {
            "nuclis_fisics": self.nuclis_fisics,
            "processadors_logics": self.processadors_logics,
            "processadors_disponibles": len(
                self.proces.cpu_affinity()
            ),
            "ram_total_gib": ram.total / 1024**3
        }

    def mesurar(self):

        ram = psutil.virtual_memory()

        cpu_proces = self.proces.cpu_percent(
            interval=None
        )

        cpu_total = psutil.cpu_percent(
            interval=None
        )

        memoria_proces = self.proces.memory_info()

        return {
            "temps_s": perf_counter() - self.inici,
            "cpu_total_percent": cpu_total,
            "cpu_proces_brut_percent": cpu_proces,
            "cpu_proces_percent": (
                cpu_proces / self.processadors_logics
            ),
            "ram_proces_mib": (
                memoria_proces.rss / 1024**2
            ),
            "ram_total_gib": ram.total / 1024**3,
            "ram_disponible_gib": (
                ram.available / 1024**3
            ),
            "ram_total_percent": ram.percent,
            "fils_proces": self.proces.num_threads()
        }
