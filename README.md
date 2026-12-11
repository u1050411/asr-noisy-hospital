# Automatic Speech Recognition in a Noisy Hospital Environment

Codi del projecte: reconeixement de veu de converses mèdiques amb soroll d'hospital. Avalua models preentrenats
sobre MedDialog-Audio i adapta Whisper amb LoRA a l'anglès mèdic i al català.

Per a cada model i condició de soroll calcula el WER, el CER, el MTRA (termes mèdics), el BERTScore i el RTF. Cap
model talla l'àudio: Whisper transcriu per finestres els àudios de més de 30 s (long-form), i Wav2Vec2 i HuBERT els
reben sencers. Amb un índex que porti la columna `idioma` (en, es, ca) també avalua i entrena en castellà i en
català.

| Fitxer | Què fa |
|---|---|
| `dataset.py` | llegeix l'índex CSV, carrega cada àudio a 16 kHz i fa la partició per diàleg |
| `model.py` | carrega els models i transcriu, sense límit de durada |
| `utils.py` | normalització del text i les mètriques |
| `logger.py` | seguiment del procés amb TensorBoard, com a la sessió 5 d'ICS-2026 |
| `main.py` | avalua els models i desa els resultats |
| `entrenar.py` | afina Whisper amb LoRA, partint les dades per diàleg |
| `cerca.py` | cerca d'hiperparàmetres amb Optuna (Experiment 5) |
| `exporta.py` | fusiona un adaptador amb el seu model per convertir-lo a whisper.cpp o OpenVINO |
| `termes_medics*.txt` | els termes mèdics del MTRA: 316 en anglès, 490 en castellà i 473 en català |
| `MANUAL.md` | les ordres de cada experiment de la memòria |

## Instal·lació

Calen Python 3.12 i una GPU amb CUDA.

```bash
pip install -r requirements.txt
```

Els models es baixen de Hugging Face. Al servidor del laboratori es feien servir des de la memòria cau, sense xarxa
(`HF_HUB_OFFLINE=1` a `main.py` i `entrenar.py`); en un altre ordinador, la primera vegada cal `HF_HUB_OFFLINE=0`.

## Avaluació

```bash
python main.py              # 30% del corpus (per defecte)
python main.py --index /opt/datasets/meddialog/index_10pc.csv
python main.py --limit 24   # prova ràpida
```

Els resultats es desen a `/srv/lab/resultats`, amb el nom de qui l'executa: `resultats_30pc_USUARI.csv` (un àudio
per fila) i `resultats_30pc_USUARI_resum.csv` (per model i per condició, durada, idioma i tot junt: WER per àudio i
de corpus, CER, errors, buides, bucles, MTRA, BERTScore i RTF). Amb `--sortida` es pot triar un altre fitxer. Les
proves amb `--limit` porten `_limitN` al nom i no sobreescriuen l'experiment complet.

El CSV es desa cada 25 lots. Si l'execució mor a mitges, n'hi ha prou de tornar a llançar la mateixa ordre: les
transcripcions fetes es conserven i només es transcriuen els àudios que falten.

Seguiment amb TensorBoard mentre s'executa:

```bash
tensorboard --logdir /srv/lab/resultats/logs_USUARI --port 6006
```

## Entrenament amb LoRA

`entrenar.py` afina Whisper (per defecte large-v3) amb LoRA: entrena uns 15 milions de paràmetres nous (r = 32) i
deixa congelats els 1.543 milions del model. Les dades es parteixen per diàleg (90% entrenament, 5% validació, 5%
prova), amb totes les condicions de soroll de cada frase al mateix conjunt, i només s'entrena amb àudios de fins a
30 s.

```bash
python entrenar.py                   # 30% del corpus (per defecte)
python entrenar.py --max_passos 20   # prova ràpida
```

L'adaptador i la partició es desen a `/srv/lab/resultats/lora_30pc_hospital_USUARI/`. Cada `--valida_cada` passos
es transcriu una mostra fixa de validació: l'adaptador que es desa és el del millor WER de validació entre els passos
que no tenen més hipòtesis buides que el model de partida ni més del doble de bucles (`seleccio.json`; totes les
validacions a `validacio.jsonl` i l'ordre exacta a `protocol.json`). Cada `--desa_cada` passos es desa un punt de control a la
subcarpeta `darrer`: si l'execució mor, la mateixa ordre reprèn exactament on era.

Per comparar el model afinat amb l'original sobre les mateixes converses de prova:

```bash
D=/srv/lab/resultats/lora_30pc_hospital_USUARI
python main.py --models large-v3 --split $D/split.json
python main.py --models large-v3 --split $D/split.json --adaptador $D/adaptador
```

A TensorBoard, `Loss/train` i `Loss/val` mostren l'aprenentatge a cada època, `Entrenament/*` la loss, el learning
rate i el temps restant pas a pas, i `Validacio/*` el WER, les buides i els bucles de cada validació.

## Experiments de la memòria

Les ordres de cada experiment són a `MANUAL.md`. Els camins (`/srv/lab/...`, `/opt/...`) són els del servidor del
laboratori on es van fer; en un altre ordinador s'han de canviar pels propis.

## Dades

El corpus principal és [MedDialog-Audio](https://huggingface.co/datasets/aline-gassenn/MedDialog-Audio). Cada
programa treballa a partir d'un índex CSV amb, com a mínim, les columnes `fitxer`, `dialeg`, `parlant`, `condicio`,
`durada_s` i `transcripcio`, i `idioma` si no és anglès. Els índexs de les dades en català i de les proves d'oblit es
van preparar a part i no formen part d'aquest repositori.
