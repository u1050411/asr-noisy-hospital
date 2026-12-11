"""Benchmark de MedDialog-Audio: models preentrenats o afinats amb WER, CER, MTRA, BERTScore i RTF."""
from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable, List

# Abans d'importar transformers: models de la memòria cau del servidor, sense xarxa
os.environ.setdefault('HF_HOME', '/opt/models')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import MedDialogDataset, collate_batch
from logger import TensorboardLogger
from model import MODELS, Transcriptor, es_whisper
from utils import bertscore, bucle, cer, errors, mtra, normalitzar, sospita_bucle, wer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# Carpeta comuna: tothom hi pot llegir els resultats de tothom
DIR_RESULTATS = Path('/srv/lab/resultats')

# Cada quants lots es desa el CSV: si l'execució mor, es perden pocs minuts
LOTS_PER_DESAT = 25


def transcriure(model: Transcriptor, loader: DataLoader, df: pd.DataFrame, tb: TensorboardLogger,
                desar: Callable[[], None], idioma: str = 'en'):
    index_df = loader.dataset.index_df
    t0 = time.time()
    for i, (audios, idxs) in enumerate(loader, 1):
        textos = model(audios, idioma)
        # Temps de tot el lot, lectura de l'àudio inclosa, com a la mesura de temps de l'Experiment 7
        segons, t0 = time.time() - t0, time.time()
        # Cada transcripció torna al seu lloc de l'índex, sigui quin sigui l'ordre del loader
        df.loc[idxs, 'hipotesi'] = textos
        # El temps del lot es reparteix per durada: la suma entre la durada de l'àudio és el RTF
        durades = df.loc[idxs, 'durada_s']
        df.loc[idxs, 'segons'] = segons * durades / durades.sum()
        tb.log_lot(index_df.loc[idxs], textos, segons)
        if i % LOTS_PER_DESAT == 0:
            desar()


def transcriure_files(model: Transcriptor, nom: str, dataset: MedDialogDataset, df: pd.DataFrame, files: List[int],
                      config: dict, tb: TensorboardLogger, desar: Callable[[], None]):
    """Transcriu les files indicades, idioma per idioma: Whisper rep l'idioma fixat a cada lot."""
    # Només Whisper va en lots: en els CTC, igualar la durada dels àudios
    # del lot pot afegir lletres espúries al final
    lot = config['batch_size'] if es_whisper(nom) else 1
    for idioma in sorted(df.loc[files, 'idioma'].unique()):
        pendents = [i for i in files if df.at[i, 'idioma'] == idioma]
        # Whisper en lots d'àudios de durada semblant, dels més llargs als més
        # curts: si un lot barreja curts i llargs, tot el lot passa pel mode de
        # finestres, més lent, i començar pels llargs fa aparèixer de seguida
        # una possible manca de memòria
        if es_whisper(nom):
            pendents = df.loc[pendents, 'durada_s'].sort_values(ascending=False, kind='stable').index.tolist()
        loader = DataLoader(dataset, batch_size=lot, sampler=pendents, collate_fn=collate_batch)
        logger.info(f"{nom}: {len(pendents):,} àudios en {idioma}")
        transcriure(model, loader, df, tb, desar, idioma)


def avaluar(config: dict, tb: TensorboardLogger) -> pd.DataFrame:
    index_df = pd.read_csv(config['index'])
    if 'idioma' not in index_df:
        index_df = index_df.assign(idioma='en')
    if config['split']:
        # Només els diàlegs de prova: els que el model afinat no ha vist mai
        prova = set(json.loads(config['split'].read_text(encoding='utf-8'))['test'])
        index_df = index_df[index_df['dialeg'].astype(str).isin(prova)]
    dataset = MedDialogDataset(index_df, config['limit'])
    # Si queda el CSV d'una execució interrompuda, es reprèn d'on era: es
    # conserven les transcripcions fetes i només es passen els àudios que falten
    fets = pd.read_csv(config['sortida']) if config['sortida'].exists() else None
    resultats = []
    desar = lambda: pd.concat(resultats, ignore_index=True).to_csv(config['sortida'], index=False)
    for nom in config['models']:
        # L'adaptador LoRA d'entrenar.py només s'aplica als models Whisper
        adaptador = config['adaptador'] if es_whisper(nom) else None
        df = dataset.index_df.copy()
        df['model'] = nom + ('+lora' if adaptador else '') + ('+guardia' if config['guardia'] and adaptador else '')
        df['hipotesi'], df['segons'] = '', np.nan
        if fets is not None:
            previs = fets[fets['model'] == df['model'].iat[0]].set_index('fitxer')
            # Una hipòtesi buida no es distingeix d'un àudio no fet: es torna a transcriure
            df['hipotesi'] = df['fitxer'].map(previs['hipotesi']).fillna('')
            if 'segons' in previs:
                df['segons'] = df['fitxer'].map(previs['segons'])
        resultats.append(df)
        pendents = df.index[df['hipotesi'] == ''].tolist()
        logger.info(f"{nom}: {MODELS.get(nom, nom)} sobre {len(dataset):,} àudios"
                    + (f" ({len(dataset) - len(pendents):,} ja fets)" if fets is not None else ''))
        if pendents:
            model = Transcriptor(nom, device, adaptador, config['generacio'], config['trossos'])
            tb.inici_model(nom, df.loc[pendents])
            transcriure_files(model, nom, dataset, df, pendents, config, tb, desar)
            # Desat després de cada model: si una execució de 8 hores falla,
            # no es perden les transcripcions ja fetes
            desar()
            # La GPU és compartida: cada model s'allibera abans de carregar el següent
            del model
            torch.cuda.empty_cache()
        if config['guardia'] and adaptador:
            # Guardià de bucles (Experiment 3): les transcripcions que semblen un bucle es tornen
            # a fer amb el model original, sense l'adaptador
            sospitoses = [i for i in df.index if sospita_bucle(normalitzar(df.at[i, 'hipotesi'], df.at[i, 'idioma']))]
            logger.info(f"{nom}: el guardià torna a transcriure {len(sospitoses)} àudios amb el model original")
            if sospitoses:
                model = Transcriptor(nom, device, None, config['generacio'], config['trossos'])
                tb.inici_model(f"{nom}_guardia", df.loc[sospitoses])
                transcriure_files(model, nom, dataset, df, sospitoses, config, tb, desar)
                desar()
                del model
                torch.cuda.empty_cache()

    res = pd.concat(resultats, ignore_index=True)
    res['ref_norm'] = [normalitzar(t, i) for t, i in zip(res['transcripcio'], res['idioma'])]
    res['hip_norm'] = [normalitzar(t, i) for t, i in zip(res['hipotesi'], res['idioma'])]
    res['wer'] = [wer(r, h) for r, h in zip(res['ref_norm'], res['hip_norm'])]
    res['cer'] = [cer(r, h) for r, h in zip(res['ref_norm'], res['hip_norm'])]
    res[['S', 'D', 'I', 'N']] = [errors(r, h) for r, h in zip(res['ref_norm'], res['hip_norm'])]
    res['bucle'] = [bucle(r, h) for r, h in zip(res['ref_norm'], res['hip_norm'])]
    res['mtra'] = [mtra(r, h, i) for r, h, i in zip(res['ref_norm'], res['hip_norm'], res['idioma'])]
    for idioma in sorted(res['idioma'].unique()):
        amb_text = (res['ref_norm'] != '') & (res['hip_norm'] != '') & (res['idioma'] == idioma)
        if amb_text.any():
            logger.info(f"BERTScore sobre {amb_text.sum():,} parells en {idioma}")
            tb.log_fase(f"BERTScore sobre {amb_text.sum():,} parells en {idioma}")
            res.loc[amb_text, 'bertscore'] = bertscore(res.loc[amb_text, 'hip_norm'].tolist(),
                                                       res.loc[amb_text, 'ref_norm'].tolist(), device.type, idioma)
    return res


def resumir(res: pd.DataFrame) -> pd.DataFrame:
    """Les mateixes xifres que la línia de base E34: per condició, per durada, per idioma i amb tot junt."""
    if 'bertscore' not in res:
        res['bertscore'] = np.nan
    res = res.assign(durada=np.where(res['durada_s'] <= 30, 'curt', 'llarg'), tots='tots')
    res['condicio_durada'] = res['condicio'] + '_' + res['durada']
    res['idioma_durada'] = res['idioma'] + '_' + res['durada']
    files = []
    for grup in ('condicio', 'durada', 'condicio_durada', 'idioma', 'idioma_durada', 'tots'):
        files.append(res.groupby(['model', grup])
                        .agg(n=('wer', 'size'), WER=('wer', 'mean'), CER=('cer', 'mean'), S=('S', 'sum'),
                             D=('D', 'sum'), I=('I', 'sum'), N=('N', 'sum'),
                             buides=('hip_norm', lambda h: int((h == '').sum())), bucles=('bucle', 'sum'),
                             MTRA=('mtra', 'mean'), BERTScore=('bertscore', 'mean'),
                             segons=('segons', 'sum'), durada_s=('durada_s', 'sum'))
                        .reset_index().rename(columns={grup: 'condicio'}))
    resum = pd.concat(files, ignore_index=True)
    # WER: mitjana per àudio. WER_corpus: tots els errors entre totes les paraules
    resum.insert(4, 'WER_corpus', (resum['S'] + resum['D'] + resum['I']) / resum['N'])
    # RTF: segons de càlcul per segon d'àudio (per sota d'1, més ràpid que el temps real)
    resum['RTF'] = resum.pop('segons') / resum.pop('durada_s')
    return resum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", help="index CSV dels àudios", default="/opt/datasets/meddialog/index_30pc.csv")
    parser.add_argument("--models", help="models separats per comes (noms de MODELS, de Hugging Face o carpetes)",
                        default="whisper,wav2vec2,hubert,large-v3")
    parser.add_argument("--batch_size", help="àudios per lot a la GPU (només Whisper)", type=int, default=8)
    parser.add_argument("--limit", help="avalua només els N primers àudios", type=int, default=None)
    parser.add_argument("--sortida", help=f"CSV de resultats per àudio (per defecte a {DIR_RESULTATS})", type=Path)
    parser.add_argument("--adaptador", help="carpeta d'un adaptador LoRA d'entrenar.py", type=Path)
    parser.add_argument("--split", help="split.json d'entrenar.py: avalua només els diàlegs de prova", type=Path)
    parser.add_argument("--guardia", help="torna a transcriure amb el model original les sortides amb bucles",
                        action="store_true")
    parser.add_argument("--generacio", help="opcions de descodificació en JSON, p. ex. '{\"num_beams\": 5}'",
                        type=json.loads, default=None)
    parser.add_argument("--trossos", help="transcriu els àudios de més de 30 s per trossos tallats per energia",
                        action="store_true")
    args = parser.parse_args()

    # index_30pc.csv -> 30pc: l'etiqueta de l'experiment surt del nom de l'índex
    etiqueta = (Path(args.index).stem.replace('index_', '')
                + ("_prova" if args.split else "") + ("_lora" if args.adaptador else ""))
    usuari = getpass.getuser()
    if args.sortida is None:
        # Un fitxer per usuari, i un altre per a les proves amb --limit,
        # perquè cap execució no trepitgi una altra
        nom = f"resultats_{etiqueta}_{usuari}" + (f"_limit{args.limit}" if args.limit else "")
        args.sortida = DIR_RESULTATS / f"{nom}.csv"
    args.sortida.parent.mkdir(parents=True, exist_ok=True)
    tb = TensorboardLogger(args.sortida.parent / f"logs_{usuari}", etiqueta)
    logger.info(f"Seguiment: tensorboard --logdir {tb.logdir.parent}")

    config = {
        "index": args.index,
        "models": [m.strip() for m in args.models.split(",") if m.strip()],
        "batch_size": args.batch_size,
        "limit": args.limit,
        "sortida": args.sortida,
        "adaptador": args.adaptador,
        "split": args.split,
        "guardia": args.guardia,
        "generacio": args.generacio,
        "trossos": args.trossos,
    }
    res = avaluar(config, tb)
    resum = resumir(res)
    res.to_csv(args.sortida, index=False)
    resum.to_csv(args.sortida.with_stem(f"{args.sortida.stem}_resum"), index=False)
    tb.log_resum(resum)
    logger.info(f"Resultats a {args.sortida}\n{resum[resum['condicio'] == 'tots'].to_string(index=False)}")


if __name__ == "__main__":
    main()
