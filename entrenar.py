"""Afinament de Whisper amb LoRA sobre MedDialog-Audio (o un índex amb la columna 'idioma'), partint les dades per diàleg."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

# Abans d'importar transformers: models de la memòria cau del servidor, sense xarxa
os.environ.setdefault('HF_HOME', '/opt/models')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import pandas as pd
import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup

from dataset import SAMPLE_RATE, MedDialogDataset, collate_batch, partir_per_dialeg
from logger import TensorboardLogger
from model import repositori, transcriure_whisper
from utils import normalitzar, wer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# Carpeta comuna: tothom hi pot llegir els resultats de tothom
DIR_RESULTATS = Path('/srv/lab/resultats')

# Whisper veu 30 s per exemple: amb un àudio més llarg i el text sencer
# aprendria a inventar-se la part que no sent
DURADA_MAX = 30


def collate_entrenament(processor: WhisperProcessor, index_df: pd.DataFrame, marques_temps: bool = False):
    tok = processor.tokenizer
    inici, marca_0 = tok.convert_tokens_to_ids('<|startoftranscript|>'), tok.convert_tokens_to_ids('<|0.00|>')

    def collate(batch):
        audios, idxs = zip(*batch)
        x = processor.feature_extractor(list(audios), sampling_rate=SAMPLE_RATE, return_tensors='pt').input_features
        seqs = []
        for i in idxs:
            # Els tokens d'inici porten l'idioma de cada àudio: un lot pot barrejar català, castellà i anglès
            idioma, text = index_df.at[i, 'idioma'], index_df.at[i, 'transcripcio']
            if marques_temps and i % 2 == 0:
                # Experiment 3: la meitat de les etiquetes porten les marques de temps de Whisper, amb tot
                # l'àudio com un sol segment (de 0 a la durada, en passos de 0,02 s); l'altra meitat, sense
                tok.set_prefix_tokens(language=idioma, task='transcribe', predict_timestamps=True)
                fi = min(int(round(float(index_df.at[i, 'durada_s']) / 0.02)), 1500)
                seqs.append((list(tok.prefix_tokens) + [marca_0] + tok(text, add_special_tokens=False).input_ids
                             + [marca_0 + fi, tok.eos_token_id])[:448])
            else:
                tok.set_prefix_tokens(language=idioma, task='transcribe', predict_timestamps=False)
                seqs.append(tok(text, truncation=True, max_length=448).input_ids)
        # El farciment no compta a la loss (-100) i el model ja hi posa el token d'inici
        y = torch.full((len(seqs), max(len(s) for s in seqs)), -100, dtype=torch.long)
        for j, s in enumerate(seqs):
            y[j, :len(s)] = torch.tensor(s, dtype=torch.long)
        return x, (y[:, 1:] if (y[:, 0] == inici).all() else y)
    return collate


def desar_estat(model, optimizer, scheduler, estat: dict, carpeta: Path):
    """Adaptador, optimitzador i posició: amb això l'entrenament continua exactament on era."""
    # Primer en una carpeta nova i després s'intercanvia: si mor a mig desar, el punt anterior queda sencer
    nova = carpeta.with_name(carpeta.name + '.nou')
    model.save_pretrained(nova)
    torch.save({'estat': estat, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()},
               nova / 'estat.pt')
    shutil.rmtree(carpeta, ignore_errors=True)
    nova.rename(carpeta)


def escriure_protocol(config: dict):
    """Amb què s'ha entrenat: l'ordre, les empremtes del codi i les versions, per poder-ho repetir."""
    codi = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(Path(__file__).parent.glob('*.py'))}
    versions = {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__}
    protocol = {'ordre': ' '.join(sys.argv), 'codi': codi, 'versions': versions,
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in config.items() if not callable(v)}}
    (config['sortida'] / 'protocol.json').write_text(json.dumps(protocol, indent=1), encoding='utf-8')


def train_single_epoch(model, loader: DataLoader, optimizer, scheduler, config: dict,
                       tb: TensorboardLogger, estat: dict, comprova: Callable[[int], None]) -> float:
    model.train()
    losses = []
    # El comptador de lots continua des d'on s'havia quedat l'època si es reprèn
    for i, (x, y) in enumerate(loader, estat['lots'] + 1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            loss = model(input_features=x.to(device), labels=y.to(device)).loss
        # Acumulació de gradient: lot efectiu = batch_size x acumula
        (loss / config['acumula']).backward()
        losses.append(loss.item())
        if i % config['acumula'] == 0:
            if config['retall'] > 0:
                # Retall del gradient: un lot estrany no pot moure l'adaptador més d'una norma fixada
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config['retall'])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            estat['pas'], estat['lots'] = estat['pas'] + 1, i
            if estat['pas'] % 10 == 0:
                tb.log_pas(estat['pas'], float(np.mean(losses[-10 * config['acumula']:])), scheduler.get_last_lr()[0])
            # Primer la comprovació i després el punt de control: així el punt ja sap quin és el millor pas
            if estat['pas'] % config['valida_cada'] == 0 or estat['pas'] >= config['passos']:
                comprova(estat['pas'])
            if estat['pas'] % config['desa_cada'] == 0:
                desar_estat(model, optimizer, scheduler, estat, config['sortida'] / 'darrer')
            if estat['pas'] >= config['passos']:
                break
    return float(np.mean(losses))


def eval_single_epoch(model, loader: DataLoader) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                losses.append(model(input_features=x.to(device), labels=y.to(device)).loss.item())
    return float(np.mean(losses))


def validar(model, processor: WhisperProcessor, mostra: pd.DataFrame, config: dict) -> dict:
    """
    Transcriu la mostra de validació amb l'adaptador tal com és ara i mesura el que la loss no veu:
    WER per condició i per durada, hipòtesis buides i bucles (més del doble de paraules que la referència).
    """
    model.eval()
    dades = MedDialogDataset(mostra)
    # Dels més llargs als més curts, com al benchmark: els lots de durada semblant van més de pressa
    ordre = dades.index_df['durada_s'].sort_values(ascending=False, kind='stable').index.tolist()
    hipotesis = [''] * len(dades)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        # Idioma per idioma: Whisper rep l'idioma fixat a cada lot
        for idioma in sorted(dades.index_df['idioma'].unique()):
            ordre_idioma = [i for i in ordre if dades.index_df.at[i, 'idioma'] == idioma]
            loader = DataLoader(dades, batch_size=config['valida_lot'], sampler=ordre_idioma, collate_fn=collate_batch)
            for audios, idxs in loader:
                for i, text in zip(idxs, transcriure_whisper(model, processor, audios, device, idioma)):
                    hipotesis[i] = text
    model.train()
    idiomes = dades.index_df['idioma']
    files = dades.index_df.assign(ref=[normalitzar(t, i) for t, i in zip(dades.index_df['transcripcio'], idiomes)],
                                  hip=[normalitzar(h, i) for h, i in zip(hipotesis, idiomes)])
    files['wer'] = [wer(r, h) for r, h in zip(files['ref'], files['hip'])]
    paraules = lambda s: s.str.split().str.len()
    # El criteri de tria pot deixar fora alguna condició (a la cerca de l'Experiment 5, FLEURS)
    criteri = files[~files['condicio'].isin(config['exclou'])]
    valors = {'WER': criteri['wer'].mean(), 'WER_tots': files['wer'].mean(), 'buides': (files['hip'] == '').sum(),
              'bucles': (paraules(files['hip']) > 2 * paraules(files['ref'])).sum()}
    for condicio, g in files.groupby('condicio'):
        valors[f'WER_{condicio}'] = g['wer'].mean()
    for durada, g in files.groupby(np.where(files['durada_s'] <= DURADA_MAX, 'curts', 'llargs')):
        valors[f'WER_{durada}'] = g['wer'].mean()
    for idioma, g in files.groupby('idioma'):
        valors[f'WER_{idioma}'] = g['wer'].mean()
    return {k: (int(v) if k in ('buides', 'bucles') else float(v)) for k, v in valors.items()}


def entrenar(config: dict, tb: TensorboardLogger) -> Path:
    df = pd.read_csv(config['index'])
    if 'idioma' not in df:
        df = df.assign(idioma='en')
    if config['split_fitxer']:
        # Partició ja feta (la de les dades en català, o la d'un altre entrenament per comparar-hi)
        split = json.loads(Path(config['split_fitxer']).read_text(encoding='utf-8'))
    else:
        split = partir_per_dialeg(df, config['prop_test'], config['prop_val'], config['llavor'])
    config['sortida'].mkdir(parents=True, exist_ok=True)
    (config['sortida'] / 'split.json').write_text(json.dumps(split), encoding='utf-8')
    dialeg, curts = df['dialeg'].astype(str), df['durada_s'] <= DURADA_MAX
    train = MedDialogDataset(df[dialeg.isin(split['train']) & curts])
    val = MedDialogDataset(df[dialeg.isin(split['val']) & curts])
    # Mostra fixa de validació que es transcriu de debò: curts i llargs de totes les condicions,
    # sempre els mateixos àudios, perquè les comprovacions siguin comparables entre passos
    validacio = df[dialeg.isin(split['val'])]
    mostra = validacio.sample(n=min(config['valida_n'], len(validacio)), random_state=config['llavor'])
    logger.info(f"Entrenament: {len(train):,} àudios | validació: {len(val):,} (en transcriu {len(mostra)}) "
                f"| prova: {len(split['test'])} diàlegs")
    lots_per_epoca = -(-len(train) // config['batch_size'])
    config['passos'] = min(config['epochs'] * (lots_per_epoca // config['acumula']),
                           config['max_passos'] or float('inf'))
    escriure_protocol(config)

    # Si queda el punt de control d'una execució interrompuda, es reprèn d'allà
    darrer = config['sortida'] / 'darrer'
    punt = torch.load(darrer / 'estat.pt', weights_only=False) if (darrer / 'estat.pt').exists() else None
    estat = punt['estat'] if punt else {'epoca': 0, 'lots': 0, 'pas': 0, 'millor': float('inf'), 'millor_pas': None}
    if estat['pas'] >= config['passos']:
        logger.info(f"L'entrenament ja és complet ({estat['pas']:,} passos)")
        return config['sortida'] / 'adaptador'

    # El model base es pot donar pel nom curt de main.py (large-v3, turbo, tiny...), de Hugging Face o per la carpeta
    processor = WhisperProcessor.from_pretrained(repositori(config['model']), language='en', task='transcribe')
    model = WhisperForConditionalGeneration.from_pretrained(repositori(config['model']))
    # Només es calcula la loss: la configuració de generació no hi intervé
    model.config.forced_decoder_ids, model.config.suppress_tokens, model.config.use_cache = None, [], False
    # Recalcula les activacions en lloc de desar-les: més lent, però cap a la GPU compartida
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if punt:
        model = PeftModel.from_pretrained(model, str(darrer), is_trainable=True)
    elif config['adaptador_inicial']:
        # Es continua un adaptador ja entrenat (Experiment 4: l'anglès E35 amb FLEURS i després amb català)
        model = PeftModel.from_pretrained(model, str(config['adaptador_inicial']), is_trainable=True)
        logger.info(f"Adaptador inicial: {config['adaptador_inicial']}")
    else:
        model = get_peft_model(model, LoraConfig(r=config['r'], lora_alpha=2 * config['r'],
                                                 lora_dropout=config['dropout_lora'], target_modules=config['moduls']))
    model.to(device)
    entrenables, totals = model.get_nb_trainable_parameters()
    logger.info(f"Paràmetres entrenables: {entrenables:,} de {totals:,} ({100 * entrenables / totals:.2f}%)")

    def comprova(pas: int):
        """Valida transcrivint i decideix si aquest pas és el millor adaptador fins ara."""
        valors = validar(model, processor, mostra, config)
        tb.log_validacio(pas, valors)
        # El pas 0 és el model de partida, abans d'entrenar: és el llistó de buides, bucles i WER que cal superar
        base = estat.setdefault('base', valors)
        # Un punt és elegible si no calla ni s'inventa text més que el model de partida (tolerància
        # del doble en bucles, igual per a curts i llargs: E33 es va aturar per una sola mostra llarga)
        elegible = valors['buides'] <= base['buides'] and valors['bucles'] <= 2 * max(1, base['bucles'])
        if elegible and valors['WER'] < min(estat['millor'], base['WER']) and pas > 0:
            # Es desa l'adaptador amb el millor WER de validació entre els elegibles: només els pesos de LoRA
            estat['millor'], estat['millor_pas'] = valors['WER'], pas
            model.save_pretrained(config['sortida'] / 'adaptador')
            seleccio = {'pas': pas, 'motiu': 'millor WER de validació sense buides ni bucles nous', **valors}
            (config['sortida'] / 'seleccio.json').write_text(json.dumps(seleccio, indent=1), encoding='utf-8')
        with (config['sortida'] / 'validacio.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'pas': pas, 'elegible': elegible, **valors}) + '\n')
        logger.info(f"Validació al pas {pas:,}: WER {100 * valors['WER']:.2f}% | buides {valors['buides']} "
                    f"| bucles {valors['bucles']}" + ('' if elegible else ' | NO elegible'))
        if config.get('informa') and pas > 0:
            # La cerca d'hiperparàmetres (cerca.py) rep el millor WER elegible fins ara i pot aturar la prova
            config['informa'](pas, estat['millor'] if estat['millor_pas'] is not None else valors['WER'])

    torch.manual_seed(config['llavor'])
    collate = collate_entrenament(processor, train.index_df, config['marques_temps'])
    # La loss de validació, sempre sense marques de temps: així és comparable entre entrenaments
    val_loader = DataLoader(val, batch_size=config['batch_size'], collate_fn=collate_entrenament(processor, val.index_df))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config['lr'])
    # La taxa puja de mica en mica durant el primer 10% (--escalfament): els primers passos són els més inestables
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config['escalfament'] * config['passos']),
                                                config['passos'])
    if punt:
        optimizer.load_state_dict(punt['optimizer'])
        scheduler.load_state_dict(punt['scheduler'])
        logger.info(f"Represa: època {estat['epoca'] + 1}, lot {estat['lots']:,}, pas {estat['pas']:,}")
    if 'base' not in estat:
        comprova(0)

    tb.inici_entrenament(config['passos'], estat['pas'])
    for epoca in range(estat['epoca'], config['epochs']):
        # L'ordre de cada època només depèn de la llavor: en reprendre, es salten els lots ja fets
        ordre = torch.randperm(len(train), generator=torch.Generator().manual_seed(config['llavor'] + epoca))
        train_loader = DataLoader(train, batch_size=config['batch_size'], collate_fn=collate,
                                  sampler=ordre.tolist()[estat['lots'] * config['batch_size']:])
        train_loss = train_single_epoch(model, train_loader, optimizer, scheduler, config, tb, estat, comprova)
        val_loss = eval_single_epoch(model, val_loader)
        tb.log_epoca(epoca, train_loss, val_loss)
        logger.info(f"Època {epoca + 1}/{config['epochs']}: loss d'entrenament {train_loss:.4f}, de validació {val_loss:.4f}")
        estat['epoca'], estat['lots'] = epoca + 1, 0
        desar_estat(model, optimizer, scheduler, estat, darrer)
        if estat['pas'] >= config['passos']:
            break
    tb.log_fase('Acabat')
    if estat['millor_pas'] is None:
        logger.warning("Cap pas ha millorat el model de partida a la validació: no es desa cap adaptador")
    else:
        logger.info(f"Millor adaptador: pas {estat['millor_pas']:,} (WER de validació {100 * estat['millor']:.2f}%, "
                    f"partida {100 * estat['base']['WER']:.2f}%)")
    return config['sortida'] / 'adaptador'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", help="index CSV dels àudios", default="/opt/datasets/meddialog/index_30pc_hospital.csv")
    parser.add_argument("--model", help="model base a afinar", default="openai/whisper-large-v3")
    parser.add_argument("--epochs", help="passades completes per les dades d'entrenament", type=int, default=3)
    parser.add_argument("--batch_size", help="àudios per lot a la GPU", type=int, default=2)
    parser.add_argument("--acumula", help="lots que s'acumulen abans de cada pas", type=int, default=8)
    # 1e-5 i no 1e-3: amb la taxa alta l'adaptador espatlla el que el model ja sabia (proves E06 a E33)
    parser.add_argument("--lr", help="taxa d'aprenentatge", type=float, default=1e-5)
    parser.add_argument("--r", help="rang de LoRA", type=int, default=32)
    parser.add_argument("--max_passos", help="atura després de N passos (per provar)", type=int, default=None)
    parser.add_argument("--desa_cada", help="passos entre punts de control", type=int, default=50)
    parser.add_argument("--valida_cada", help="passos entre validacions transcrivint", type=int, default=250)
    parser.add_argument("--valida_n", help="àudios de validació que es transcriuen a cada comprovació", type=int, default=400)
    parser.add_argument("--valida_lot", help="àudios per lot a la validació", type=int, default=8)
    parser.add_argument("--sortida", help=f"carpeta de l'adaptador (per defecte a {DIR_RESULTATS})", type=Path)
    # Opcions dels experiments 3 a 7; per defecte, tot com a la primera versió (q_proj i v_proj, r 32)
    parser.add_argument("--split_fitxer", help="split.json amb la partició (train/val/test per 'dialeg'); si no, 90/5/5", type=Path)
    parser.add_argument("--adaptador_inicial", help="adaptador LoRA ja entrenat del qual es parteix", type=Path)
    parser.add_argument("--moduls", help="mòduls amb LoRA, separats per comes", default="q_proj,v_proj")
    parser.add_argument("--escalfament", help="fracció dels passos amb escalfament de la taxa", type=float, default=0.1)
    parser.add_argument("--retall", help="norma màxima del gradient (0: sense retall)", type=float, default=0.0)
    parser.add_argument("--dropout_lora", help="dropout de LoRA", type=float, default=0.05)
    parser.add_argument("--marques_temps", help="etiquetes amb les marques de temps de Whisper", action="store_true")
    parser.add_argument("--exclou", help="condicions que no compten per triar el pas, separades per comes", default="")
    args = parser.parse_args()

    # index_30pc.csv -> 30pc: l'etiqueta de l'experiment surt del nom de l'índex
    etiqueta = Path(args.index).stem.replace('index_', '')
    usuari = getpass.getuser()
    if args.sortida is None:
        args.sortida = DIR_RESULTATS / f"lora_{etiqueta}_{usuari}"
    tb = TensorboardLogger(args.sortida.parent / f"logs_{usuari}", f"lora_{etiqueta}")
    logger.info(f"Seguiment: tensorboard --logdir {tb.logdir.parent}")

    config = {
        "index": args.index,
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "acumula": args.acumula,
        "lr": args.lr,
        "r": args.r,
        "max_passos": args.max_passos,
        "desa_cada": args.desa_cada,
        "valida_cada": args.valida_cada,
        "valida_n": args.valida_n,
        "valida_lot": args.valida_lot,
        "sortida": args.sortida,
        "split_fitxer": args.split_fitxer,
        "adaptador_inicial": args.adaptador_inicial,
        "moduls": args.moduls.split(','),
        "escalfament": args.escalfament,
        "retall": args.retall,
        "dropout_lora": args.dropout_lora,
        "marques_temps": args.marques_temps,
        "exclou": [c for c in args.exclou.split(',') if c],
        # La mateixa partició que s'ha verificat: 90/5/5 per diàleg i llavor 42
        "prop_test": 0.05,
        "prop_val": 0.05,
        "llavor": 42,
    }
    adaptador = entrenar(config, tb)
    logger.info(f"Adaptador a {adaptador}. Per avaluar-lo amb les converses de prova:\n"
                f"  python main.py --index {args.index} --models {args.model} "
                f"--adaptador {adaptador} --split {args.sortida / 'split.json'}")


if __name__ == "__main__":
    main()
