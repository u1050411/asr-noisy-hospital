"""Fusiona un adaptador LoRA amb el seu model base i desa un model Whisper normal, per convertir-lo a whisper.cpp o OpenVINO."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

# Abans d'importar transformers: models de la memòria cau del servidor, sense xarxa
os.environ.setdefault('HF_HOME', '/opt/models')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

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

    # En float32: la conversió posterior (a 5 o a 8 bits) parteix dels pesos sencers
    model = WhisperForConditionalGeneration.from_pretrained(repositori(args.model))
    model = PeftModel.from_pretrained(model, str(args.adaptador)).merge_and_unload()
    model.save_pretrained(args.sortida)
    WhisperProcessor.from_pretrained(repositori(args.model)).save_pretrained(args.sortida)
    logger.info(f"Model fusionat a {args.sortida}: es pot fer servir a main.py amb --models {args.sortida}")


if __name__ == "__main__":
    main()
