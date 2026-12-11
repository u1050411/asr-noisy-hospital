"""Seguiment del procés amb TensorBoard, com el TensorboardLogger de la sessió 5 d'ICS-2026."""
from __future__ import annotations

import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

from utils import normalitzar, wer

# Cada quants àudios s'escriu un punt: prou sovint per seguir-ho sense omplir el disc
LOG_CADA = 200


class TensorboardLogger:

    def __init__(self, carpeta: Path, experiment: str):
        # Una carpeta per execució: TensorBoard mostra cada una com una corba separada
        self.logdir = carpeta / f"{experiment}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        self.writer = SummaryWriter(log_dir=str(self.logdir))
        self.fases = 0

    def log_fase(self, text: str):
        # Un pas per fase: amb el mateix pas, TensorBoard només en mostraria una
        self.writer.add_text('Fases', f"{datetime.now().strftime('%H:%M:%S')} {text}", self.fases)
        self.fases += 1
        self.writer.flush()

    def inici_model(self, model: str, index_df: pd.DataFrame):
        self.model, self.total, self.total_segons = model, len(index_df), index_df['durada_s'].sum()
        self.audios, self.segons, self.t0, self.lot_max = 0, 0.0, time.time(), 0.0
        self.paraules_ref = self.paraules_hip = self.buides = 0
        # Suma i recompte del WER: global, per condició i per durada
        self.wer = defaultdict(lambda: [0.0, 0])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.log_fase(f"Inici de {model} ({self.total:,} àudios)")

    def log_lot(self, files: pd.DataFrame, textos: List[str], segons_lot: float):
        idiomes = files['idioma'] if 'idioma' in files else ['en'] * len(files)
        for ref, hip, condicio, durada, idioma in zip(files['transcripcio'], textos, files['condicio'],
                                                     files['durada_s'], idiomes):
            ref, hip = normalitzar(ref, idioma), normalitzar(hip, idioma)
            self.paraules_ref += len(ref.split())
            self.paraules_hip += len(hip.split())
            self.buides += int(not hip)
            w = wer(ref, hip)
            if w is not None:
                for grup in ('global', condicio, 'fins_30s' if durada <= 30 else 'mes_30s'):
                    self.wer[grup][0] += w
                    self.wer[grup][1] += 1
        anteriors, self.audios = self.audios, self.audios + len(textos)
        self.segons += files['durada_s'].sum()
        self.lot_max = max(self.lot_max, segons_lot)
        if self.audios // LOG_CADA > anteriors // LOG_CADA or self.audios == self.total:
            self._escriu()

    def _escriu(self):
        velocitat = self.segons / (time.time() - self.t0)
        suma, n = self.wer['global']
        valors = {
            'Progres_pct': 100 * self.audios / self.total,
            'Temps_restant_min': max(0.0, self.total_segons - self.segons) / velocitat / 60,
            'Velocitat_x_temps_real': velocitat,
            'WER_parcial': 100 * suma / max(n, 1),
            'Hipotesis_buides_pct': 100 * self.buides / self.audios,
            # Molt per sota del 100% el model es deixa text; molt per sobre, se n'inventa
            'Paraules_transcrites_pct': 100 * self.paraules_hip / max(self.paraules_ref, 1),
            # Els pics delaten bucles de text inventat o lots amb àudios molt llargs
            'Temps_lot_max_s': self.lot_max,
        }
        if torch.cuda.is_available():
            valors['GPU_assignada_GB'] = torch.cuda.memory_allocated() / 1024**3
            valors['GPU_pic_GB'] = torch.cuda.max_memory_allocated() / 1024**3
            # Memòria lliure de tota la GPU, incloent-hi la que ocupen els altres usuaris
            valors['GPU_lliure_GB'] = torch.cuda.mem_get_info()[0] / 1024**3
        for nom, valor in valors.items():
            self.writer.add_scalar(f"{nom}/{self.model}", valor, self.audios)
        for grup, (suma, n) in self.wer.items():
            if grup != 'global':
                self.writer.add_scalar(f"WER_parcial_{self.model}/{grup}", 100 * suma / n, self.audios)
        self.lot_max = 0.0

    def inici_entrenament(self, total_passos: int, pas_inicial: int = 0):
        # El temps per pas es mesura des del pas inicial: en reprendre, els passos anteriors no compten
        self.total_passos, self.pas_inicial, self.t0 = total_passos, pas_inicial, time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.log_fase(f"Inici de l'entrenament ({total_passos:,} passos)"
                      + (f", represa al pas {pas_inicial:,}" if pas_inicial else ''))

    def log_pas(self, pas: int, loss: float, lr: float):
        segons_pas = (time.time() - self.t0) / max(pas - self.pas_inicial, 1)
        self.writer.add_scalar('Entrenament/loss', loss, pas)
        self.writer.add_scalar('Entrenament/learning_rate', lr, pas)
        self.writer.add_scalar('Entrenament/Temps_restant_min', (self.total_passos - pas) * segons_pas / 60, pas)
        if torch.cuda.is_available():
            self.writer.add_scalar('Entrenament/GPU_pic_GB', torch.cuda.max_memory_allocated() / 1024**3, pas)

    def log_epoca(self, epoca: int, train_loss: float, val_loss: float):
        # Les dues corbes juntes, com a la sessió 5 d'ICS-2026: si la de validació
        # puja mentre la d'entrenament baixa, el model memoritza (sobreajust)
        self.writer.add_scalar('Loss/train', train_loss, epoca)
        self.writer.add_scalar('Loss/val', val_loss, epoca)
        self.writer.flush()

    def log_validacio(self, pas: int, valors: dict):
        # Transcripció real de la mostra de validació: WER, buides i bucles, que la loss no veu
        for nom, valor in valors.items():
            self.writer.add_scalar(f"Validacio/{nom}", valor, pas)
        self.writer.flush()

    def log_resum(self, resum: pd.DataFrame):
        for fila in resum.itertuples():
            for metrica in ('WER', 'MTRA', 'BERTScore'):
                self.writer.add_scalar(f"{metrica}/{fila.model}/{fila.condicio}", getattr(fila, metrica), 0)
        self.writer.add_text('Resum', f"```\n{resum.to_string(index=False)}\n```")
        self.log_fase('Acabat')
