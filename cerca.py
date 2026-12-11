"""Cerca d'hiperparàmetres amb Optuna sobre les dades en català (Experiment 5): cada prova és un entrenament d'entrenar.py."""
from __future__ import annotations

import argparse
import gc
import getpass
import json
import logging
from pathlib import Path

import optuna
import torch

import entrenar
from logger import TensorboardLogger

logger = logging.getLogger(__name__)

# Carpeta comuna: tothom hi pot llegir els resultats de tothom
DIR_RESULTATS = Path('/srv/lab/resultats')

# Les tres fases de la cerca: la 1 explora i la 2 i la 3 estrenyen l'espai on la 1 va anar millor.
# `encua` són les proves que es fan primer: la recepta de partida (E43) i les millors de la fase anterior
FASES = {
    1: {'proves': 16, 'inicials': 8, 'max_passos': 1500, 'exclou': [],
        'espai': {'lr': (1e-5, 3e-4), 'r': [16, 32, 64], 'adaptador_inicial': ['E36', 'cap'],
                  'barreja': ['m30', 'm50', 'm70']},
        'encua': [{'lr': 1e-5, 'r': 32, 'adaptador_inicial': 'E36', 'barreja': 'm50'}]},
    # Des de la fase 2, FLEURS no compta per triar: són frases de la Viquipèdia llegides, el conjunt
    # menys semblant a una visita, i les receptes que milloren la resta hi empitjoren
    2: {'proves': 16, 'inicials': 4, 'max_passos': 2500, 'exclou': ['fleurs'],
        'espai': {'lr': (6.64e-5, 3.16e-4), 'r': [64, 128], 'adaptador_inicial': ['cap'], 'barreja': ['m50', 'm70']},
        'encua': [{'lr': 1.4381872209915216e-4, 'r': 128, 'adaptador_inicial': 'cap', 'barreja': 'm70'},
                  {'lr': 1.4381872209915216e-4, 'r': 64, 'adaptador_inicial': 'cap', 'barreja': 'm70'},
                  {'lr': 9.957200134839691e-05, 'r': 64, 'adaptador_inicial': 'cap', 'barreja': 'm70'}]},
    3: {'proves': 12, 'inicials': 4, 'max_passos': 2500, 'exclou': ['fleurs'],
        'espai': {'lr': (9.59e-5, 2.16e-4), 'r': [128], 'adaptador_inicial': ['cap'], 'barreja': ['m70'],
                  'moduls': ['q_proj,v_proj', 'q_proj,k_proj,v_proj,out_proj', 'q_proj,k_proj,v_proj,out_proj,fc1,fc2'],
                  'escalfament': [0.05, 0.1, 0.2], 'retall': [0.0, 1.0], 'dropout_lora': [0.0, 0.05, 0.1]},
        'encua': [{'lr': 1.4381872209915216e-4, 'r': 128, 'adaptador_inicial': 'cap', 'barreja': 'm70',
                   'moduls': moduls, 'escalfament': 0.1, 'retall': retall, 'dropout_lora': 0.05}
                  for moduls, retall in (('q_proj,v_proj', 0.0), ('q_proj,k_proj,v_proj,out_proj,fc1,fc2', 1.0),
                                         ('q_proj,k_proj,v_proj,out_proj', 0.0))]},
}


def suggereix(trial: optuna.Trial, espai: dict) -> dict:
    # La taxa en escala logarítmica, la resta d'opcions entre els valors de la llista
    proposta = {'lr': trial.suggest_float('lr', *espai['lr'], log=True)}
    for nom, valors in espai.items():
        if nom != 'lr':
            proposta[nom] = trial.suggest_categorical(nom, valors)
    return proposta


def objectiu(trial: optuna.Trial, fase: int, args) -> float:
    p = suggereix(trial, FASES[fase]['espai'])
    sortida = args.sortida / f"fase{fase}" / f"prova_{trial.number:03d}"
    config = {
        "index": args.index.format(barreja=p['barreja']),
        "model": args.model,
        "epochs": 3,
        # Lot efectiu de 16, com a tots els entrenaments
        "batch_size": 8,
        "acumula": 2,
        "lr": p['lr'],
        "r": p['r'],
        "max_passos": FASES[fase]['max_passos'],
        "desa_cada": 250,
        # Validació sencera cada 500 passos: la poda compara les proves als 500, 1.000 i 2.000
        "valida_cada": 500,
        "valida_n": 1001,
        "valida_lot": 16,
        "sortida": sortida,
        "split_fitxer": args.split_fitxer,
        "adaptador_inicial": args.adaptador_e36 if p['adaptador_inicial'] == 'E36' else None,
        "moduls": p.get('moduls', 'q_proj,v_proj').split(','),
        "escalfament": p.get('escalfament', 0.1),
        "retall": p.get('retall', 0.0),
        "dropout_lora": p.get('dropout_lora', 0.05),
        "marques_temps": False,
        "exclou": FASES[fase]['exclou'],
        "prop_test": 0.05,
        "prop_val": 0.05,
        "llavor": 42,
    }

    def informa(pas: int, valor: float):
        trial.report(valor, pas)
        if trial.should_prune():
            raise optuna.TrialPruned()

    config['informa'] = informa
    logger.info(f"Fase {fase}, prova {trial.number}: {p}")
    tb = TensorboardLogger(args.sortida / f"logs_{getpass.getuser()}", f"fase{fase}_prova{trial.number:03d}")
    podada = False
    try:
        entrenar.entrenar(config, tb)
    except optuna.TrialPruned:
        podada = True
    # La GPU s'allibera abans de la prova següent, també si aquesta s'ha podat
    gc.collect()
    torch.cuda.empty_cache()
    if podada:
        raise optuna.TrialPruned()
    # El valor de la prova és el millor WER de validació elegible; si cap pas no millora, el del model de partida
    seleccio = sortida / 'seleccio.json'
    if seleccio.exists():
        return json.loads(seleccio.read_text(encoding='utf-8'))['WER']
    return json.loads((sortida / 'validacio.jsonl').read_text(encoding='utf-8').splitlines()[0])['WER']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", help="fase de la cerca (1, 2 o 3)", type=int, choices=sorted(FASES), required=True)
    parser.add_argument("--index", help="índex de cada barreja de dades, amb {barreja} (m30, m50 o m70)", required=True)
    parser.add_argument("--split_fitxer", help="split.json comú a totes les barreges", type=Path, required=True)
    parser.add_argument("--adaptador_e36", help="adaptador E36, punt de partida possible a la fase 1", type=Path)
    parser.add_argument("--model", help="model base a afinar", default="openai/whisper-large-v3")
    parser.add_argument("--sortida", help=f"carpeta de la cerca (per defecte a {DIR_RESULTATS})", type=Path)
    args = parser.parse_args()
    if args.fase == 1 and args.adaptador_e36 is None:
        parser.error("la fase 1 també prova de partir de l'adaptador E36: cal --adaptador_e36")
    if args.sortida is None:
        args.sortida = DIR_RESULTATS / f"cerca_{getpass.getuser()}"
    args.sortida.mkdir(parents=True, exist_ok=True)

    fase = FASES[args.fase]
    # Mostreig bayesià (TPE) i poda per meitats: als 500 passos continua la meitat millor, als 1.000 la meitat d'aquesta...
    # El diari de la cerca es desa a disc: si l'execució mor, la mateixa ordre continua amb les proves que falten
    estudi = optuna.create_study(
        study_name=f"fase{args.fase}", direction='minimize', load_if_exists=True,
        storage=optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(args.sortida / 'optuna.journal'))),
        sampler=optuna.samplers.TPESampler(n_startup_trials=fase['inicials'], multivariate=True, constant_liar=True, seed=46),
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=500, reduction_factor=2))
    if not estudi.trials:
        for proposta in fase['encua']:
            estudi.enqueue_trial(proposta)
    # Les proves encuades encara no compten: només les acabades (completes, podades o fallides)
    pendents = fase['proves'] - len([t for t in estudi.trials if t.state.is_finished()])
    estudi.optimize(lambda trial: objectiu(trial, args.fase, args), n_trials=max(pendents, 0))
    logger.info(f"Millor prova de la fase {args.fase}: {estudi.best_trial.number}, WER {100 * estudi.best_value:.2f}%, "
                f"{estudi.best_params}")
    # Importància de cada hiperparàmetre (mètode per defecte d'Optuna): a la fase 1, la taxa d'aprenentatge ho explica gairebé tot
    if len([t for t in estudi.trials if t.state == optuna.trial.TrialState.COMPLETE]) > 1:
        logger.info(f"Importància: {optuna.importance.get_param_importances(estudi)}")


if __name__ == "__main__":
    main()
