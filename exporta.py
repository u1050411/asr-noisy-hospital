"""Fusiona un adaptador LoRA amb el seu model base i desa un model Whisper normal, per convertir-lo a whisper.cpp o OpenVINO."""
from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

# Abans d'importar transformers: models de la memòria cau del servidor, sense xarxa
os.environ.setdefault('HF_HOME', '/opt/models')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from model import repositori

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="model base de l'adaptador (nom de MODELS, de Hugging Face o carpeta)", required=True)
    parser.add_argument("--adaptador", help="carpeta de l'adaptador LoRA d'entrenar.py", type=Path, required=True)
    parser.add_argument("--sortida", help="carpeta del model fusionat", type=Path, required=True)
    args = parser.parse_args()

    # Amb la precisió desada del model (float16 al turbo i al large-v3): whisper.cpp també el converteix a float16
    model = WhisperForConditionalGeneration.from_pretrained(repositori(args.model))
    model = PeftModel.from_pretrained(model, str(args.adaptador)).merge_and_unload()
    model.save_pretrained(args.sortida)
    WhisperProcessor.from_pretrained(repositori(args.model)).save_pretrained(args.sortida)
    # El convertidor de whisper.cpp llegeix vocab.json i added_tokens.json, que transformers 5 ja no desa:
    # es copien del model base, com la resta de fitxers del tokenitzador
    fitxers = ['vocab.json', 'added_tokens.json', 'merges.txt', 'normalizer.json', 'special_tokens_map.json',
               'preprocessor_config.json']
    base = Path(repositori(args.model))
    if not base.is_dir():
        base = Path(snapshot_download(repositori(args.model), local_files_only=True, allow_patterns=fitxers))
    for nom in fitxers:
        if (base / nom).exists() and not (args.sortida / nom).exists():
            shutil.copy(base / nom, args.sortida / nom)
    logger.info(f"Model fusionat a {args.sortida}: es pot fer servir a main.py amb --models {args.sortida}")


if __name__ == "__main__":
    main()
