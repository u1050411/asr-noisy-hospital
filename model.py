"""Els models del benchmark: Whisper (seq2seq) i Wav2Vec2 / HuBERT (CTC)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from transformers import (AutoModelForCTC, Wav2Vec2Processor,
                          WhisperForConditionalGeneration, WhisperProcessor)

from dataset import SAMPLE_RATE

# Els tres primers són els del treball de referència (Gassenn et al., DSW 2025);
# large-v3 és el que després s'afina amb LoRA, i la resta de mides són les de l'Experiment 7.
# També es pot donar directament el nom d'un model de Hugging Face o la carpeta d'un model fusionat
MODELS = {
    'whisper': 'openai/whisper-base',
    'wav2vec2': 'facebook/wav2vec2-base-960h',
    'hubert': 'facebook/hubert-large-ls960-ft',
    'large-v3': 'openai/whisper-large-v3',
    'tiny': 'openai/whisper-tiny',
    'small': 'openai/whisper-small',
    'medium': 'openai/whisper-medium',
    'turbo': 'openai/whisper-large-v3-turbo',
}

# Whisper treballa amb finestres de 30 s: 3.000 trames de l'espectrograma
FINESTRA_WHISPER = 3000


def repositori(nom: str) -> str:
    return MODELS.get(nom, nom)


def es_whisper(nom: str) -> bool:
    config = Path(repositori(nom)) / 'config.json'
    if config.exists():
        return json.loads(config.read_text(encoding='utf-8'))['model_type'] == 'whisper'
    return 'whisper' in repositori(nom).lower()


class Transcriptor:

    def __init__(self, nom: str, device: torch.device, adaptador: Optional[Path] = None,
                 generacio: Optional[dict] = None, trossos: bool = False):
        self.device = device
        self.whisper = es_whisper(nom)
        self.generacio, self.trossos = generacio or {}, trossos
        if self.whisper:
            # En float16: la meitat de VRAM i el doble de ràpid. Whisper base, en float32, com
            # a la línia de base del treball de referència
            dtype = torch.float16 if nom != 'whisper' and device.type == 'cuda' else torch.float32
            self.processor = WhisperProcessor.from_pretrained(repositori(nom))
            self.model = WhisperForConditionalGeneration.from_pretrained(repositori(nom), dtype=dtype)
        else:
            # Els CTC sempre en float32: en mitja precisió donen resultats inestables.
            # Reben l'àudio sencer, sense cap límit de durada.
            self.processor = Wav2Vec2Processor.from_pretrained(repositori(nom))
            self.model = AutoModelForCTC.from_pretrained(repositori(nom))
        if adaptador:
            # L'adaptador LoRA d'entrenar.py s'enganxa al model base i s'hi fusiona:
            # la inferència va igual de ràpida que amb el model original
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adaptador)).merge_and_unload()
        self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, audios: List[np.ndarray], idioma: str = 'en') -> List[str]:
        if self.whisper:
            return self._whisper(audios, idioma)
        entrada = self.processor(audios, sampling_rate=SAMPLE_RATE, return_tensors='pt')
        logits = self.model(entrada.input_values.to(self.device)).logits
        return self.processor.batch_decode(torch.argmax(logits, dim=-1))

    def _whisper(self, audios: List[np.ndarray], idioma: str) -> List[str]:
        if not self.trossos:
            return transcriure_whisper(self.model, self.processor, audios, self.device, idioma, **self.generacio)
        # Cada àudio llarg es transcriu per trossos tallats on hi ha menys energia, i els textos s'ajunten
        peces, de_qui = [], []
        for k, audio in enumerate(audios):
            for peca in partir_per_energia(audio):
                peces.append(peca)
                de_qui.append(k)
        textos = transcriure_whisper(self.model, self.processor, peces, self.device, idioma, **self.generacio)
        return [' '.join(t.strip() for t, q in zip(textos, de_qui) if q == k) for k in range(len(audios))]


def partir_per_energia(audio: np.ndarray) -> List[np.ndarray]:
    """Talls de l'Experiment 3: mentre en quedin més de 30 s, es talla pel punt de menys energia entre els 18 i els 25 s."""
    sr, trossos, inici = SAMPLE_RATE, [], 0
    while (len(audio) - inici) / sr > 30:
        # Candidats cada 20 ms, i l'energia mitjana en 50 ms al voltant de cada un: el tall cau en una pausa
        candidats = range(inici + 18 * sr, min(inici + 25 * sr, len(audio) - 3 * sr) + 1, 320)
        tall = min(candidats, key=lambda k: float(np.mean(audio[max(inici, k - 400):k + 400] ** 2)))
        trossos.append(audio[inici:tall])
        inici = tall
    return trossos + [audio[inici:]]


def transcriure_whisper(model, processor: WhisperProcessor, audios: List[np.ndarray], device: torch.device,
                        idioma: str = 'en', **generacio) -> List[str]:
    """Transcripció amb Whisper sense límit de durada; la fan servir el benchmark i la validació d'entrenar.py."""
    # Sense tall: per defecte el processador retalla cada àudio als 30 s i la
    # resta es perd sense avís. Es demana l'espectrograma sencer i, si passa
    # d'una finestra, Whisper el transcriu per trams guiant-se per les seves
    # marques de temps (long-form)
    entrada = processor(audios, sampling_rate=SAMPLE_RATE, return_tensors='pt',
                        truncation=False, padding='longest', return_attention_mask=True)
    if entrada.input_features.shape[-1] <= FINESTRA_WHISPER:
        # Tots caben en una finestra: es completen fins als 30 s que espera el model
        entrada = processor(audios, sampling_rate=SAMPLE_RATE, return_tensors='pt')
        opcions = {'max_new_tokens': 440}
    else:
        opcions = {'attention_mask': entrada.attention_mask.to(device), 'return_timestamps': True}
    feats = entrada.input_features.to(device, dtype=model.dtype)
    # Idioma i tasca fixats: si no, Whisper intenta endevinar l'idioma o tradueix.
    # `generacio` són les proves de descodificació de l'Experiment 3 (cerca en feix, penalització de
    # repeticions, reintent per temperatura...): per defecte, descodificació voraç
    ids = model.generate(feats, language=idioma, task='transcribe', use_cache=True, **{**opcions, **generacio})
    return processor.batch_decode(ids, skip_special_tokens=True)
