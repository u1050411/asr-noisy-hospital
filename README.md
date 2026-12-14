# Automatic Speech Recognition in a Noisy Hospital Environment

**Reconeixement automàtic de la parla de converses metge-pacient en un entorn hospitalari sorollós**

Projecte final · Postgrau en Intel·ligència Artificial · UPC

**Autors:** Pau Jordi de Jesus Bras · Xavier Galera Franch · Carla Xifra Esser  
**Advisor:** Carlos Escolano Peinado

> Adaptem Whisper amb LoRA perquè transcrigui converses mèdiques amb soroll d’hospital, en anglès i en català, i construïm un prototip de transcriptor que funciona en local en un portàtil sense GPU dedicada.
>
> | | Model original | Model adaptat |
> |---|---|---|
> | WER en anglès mèdic amb soroll (large-v3) | 3,41 % | **2,01 %** |
> | WER amb soroll fort, b60 (large-v3) | 6,44 % | **3,85 %** |
> | WER de validació en català (millor model) | 12,08 % | **3,21 %** |
> | Prototip (turbo català, portàtil sense GPU) | — | **1,03 %** de WER, RTF 0,69 |

## Índex

- [Codi i execució](#codi-i-execució)
  - [Fitxers del repositori](#fitxers-del-repositori)
  - [Instal·lació](#installació)
  - [Avaluació](#avaluació)
  - [Entrenament amb LoRA](#entrenament-amb-lora)
  - [Experiments de la memòria](#experiments-de-la-memòria)
  - [Dades](#dades)
- [1. INTRODUCCIÓ](#1-introducció)
  - [1.1 Motivació](#11-motivació)
  - [1.2 Hipòtesi i objectius](#12-hipòtesi-i-objectius)
  - [1.3 Fases del projecte](#13-fases-del-projecte)
  - [1.4 Estructura del document](#14-estructura-del-document)
- [2. MARC DE REFERÈNCIA](#2-marc-de-referència)
    - [PUNT 1: DADES MÈDIQUES DE VEU PÚBLIQUES](#punt-1-dades-mèdiques-de-veu-públiques)
    - [PUNT 2: WHISPER (OPENAI) ÉS ROBUST I MULTILINGÜE](#punt-2-whisper-openai-és-robust-i-multilingüe)
    - [PUNT 3: ADAPTACIÓ D’UN MODEL PREENTRENAT AMB POCS PARÀMETRES](#punt-3-adaptació-dun-model-preentrenat-amb-pocs-paràmetres)
    - [PUNT 4: RISC D’ESPECIALITZACIÓ DEL MODEL](#punt-4-risc-despecialització-del-model)
- [3. METODOLOGIA](#3-metodologia)
  - [3.1 PIPELINE GENERAL](#31-pipeline-general)
  - [3.2 DADES](#32-dades)
    - [3.2.1 MedDialog-Audio](#321-meddialog-audio)
    - [3.2.2 Corpus en català i altres idiomes](#322-corpus-en-català-i-altres-idiomes)
  - [3.3 MODELS](#33-models)
  - [3.4 ADAPTACIÓ AMB LoRA](#34-adaptació-amb-lora)
    - [3.4.1 ON S’APLICA](#341-on-saplica)
    - [3.4.2 HIPERPARÀMETRES I ESTRATÈGIA D’OPTIMITZACIÓ](#342-hiperparàmetres-i-estratègia-doptimització)
  - [3.5 AVALUACIÓ](#35-avaluació)
  - [3.6 ARQUITECTURA DEL TRANSCRIPTOR](#36-arquitectura-del-transcriptor)
  - [3.7 ENTORN DE TREBALL](#37-entorn-de-treball)
- [4. RESULTATS](#4-resultats)
  - [4.1 CONDICIONS INICIALS](#41-condicions-inicials)
  - [4.2 EXPERIMENTS](#42-experiments)
    - [4.2.1 EXPERIMENT 1. MODEL DE CONTROL I COMPARACIÓ DE MODELS](#421-experiment-1-model-de-control-i-comparació-de-models)
    - [4.2.2 EXPERIMENT 2. PRIMER ENTRENAMENT AMB LoRA (DIVERGÈNCIA)](#422-experiment-2-primer-entrenament-amb-lora-divergència)
    - [4.2.3 EXPERIMENT 3. BUCLES DE REPETICIÓ I GUARDIÀ](#423-experiment-3-bucles-de-repetició-i-guardià)
    - [4.2.4 EXPERIMENT 4. ADAPTACIÓ DELS MODELS AMB DADES EN CATALÀ](#424-experiment-4-adaptació-dels-models-amb-dades-en-català)
    - [4.2.5 EXPERIMENT 5. OPTIMITZACIÓ DELS HIPERPARÀMETRES](#425-experiment-5-optimització-dels-hiperparàmetres)
    - [4.2.6 EXPERIMENT 6. MODEL DE PARTIDA I MILLOR MODEL EN CATALÀ](#426-experiment-6-model-de-partida-i-millor-model-en-català)
    - [4.2.7 EXPERIMENT 7. MIDES DE MODEL I VELOCITAT DE TRANSCRIPCIÓ](#427-experiment-7-mides-de-model-i-velocitat-de-transcripció)
    - [4.2.8 EXPERIMENT 8. CATASTROPHIC FORGETTING](#428-experiment-8-catastrophic-forgetting)
    - [4.2.9 EXPERIMENT 9. PROTOTIP DEL TRANSCRIPTOR (VERSIÓ 1)](#429-experiment-9-prototip-del-transcriptor-versió-1)
    - [4.2.10 EXPERIMENT 10. PROTOTIP DEL TRANSCRIPTOR (VERSIÓ 2)](#4210-experiment-10-prototip-del-transcriptor-versió-2)
- [5. RESUM DE LA CONFIGURACIÓ FINAL](#5-resum-de-la-configuració-final)
- [6. DISCUSSIÓ](#6-discussió)
- [7. CONCLUSIÓ](#7-conclusió)
- [8. TREBALL FUTUR](#8-treball-futur)
  - [8.1 VALIDACIÓ AMB DADES REALS](#81-validació-amb-dades-reals)
  - [8.2 MILLORES DEL MODEL](#82-millores-del-model)
  - [8.3 FUNCIONALITATS DEL TRANSCRIPTOR](#83-funcionalitats-del-transcriptor)
  - [8.4 COM ARRIBAR A L’ÚS CLÍNIC](#84-com-arribar-a-lús-clínic)
- [9. ÚS DE LA INTEL·LIGÈNCIA ARTIFICIAL](#9-ús-de-la-intelligència-artificial)
- [REFERÈNCIES](#referències)

## Codi i execució

Codi del projecte: reconeixement de veu de converses mèdiques amb soroll d'hospital. Avalua models preentrenats sobre MedDialog-Audio i adapta Whisper amb LoRA a l'anglès mèdic i al català.

Per a cada model i condició de soroll calcula el WER, el CER, el MTRA (termes mèdics), el BERTScore i el RTF. Cap model talla l'àudio: Whisper transcriu per finestres els àudios de més de 30 s (long-form), i Wav2Vec2 i HuBERT els reben sencers. Amb un índex que porti la columna `idioma` (en, es, ca) també avalua i entrena en castellà i en català.

### Fitxers del repositori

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
| [`MANUAL.md`](MANUAL.md) | les ordres de cada experiment de la memòria |
| [`prototip`](https://github.com/u1050411/asr-noisy-hospital/tree/main/prototip) | Codi font i documentació del prototip de transcriptor: experiments, resultats, informes i instruccions. |
| [`PrototipASR_V2`](https://github.com/u1050411/asr-noisy-hospital/releases/tag/PrototipASR_V2) | Release defintiu: Model, aplicació portable i codi font descarregable. |
| [`PrototipASR_V2_Portable.zip`]([https://github.com/u1050411/asr-noisy-hospital/releases/tag/PrototipASR_V2](https://github.com/u1050411/asr-noisy-hospital/releases/download/PrototipASR_V2/PrototipASR_V2_Portable.zip) | Descàrrega directa del transcriptor (Windows de 64 bits · 560 MB · Sense instal·lar Python). |


### Instal·lació

Calen Python 3.12 i una GPU amb CUDA.

```bash
pip install -r requirements.txt
```

Els models es baixen de Hugging Face. Al servidor del laboratori es feien servir des de la memòria cau, sense xarxa (`HF_HUB_OFFLINE=1` a `main.py` i `entrenar.py`); en un altre ordinador, la primera vegada cal `HF_HUB_OFFLINE=0`.

### Avaluació

```bash
python main.py              # 30% del corpus (per defecte)
python main.py --index /opt/datasets/meddialog/index_10pc.csv
python main.py --limit 24   # prova ràpida
```

Els resultats es desen a `/srv/lab/resultats`, amb el nom de qui l'executa: `resultats_30pc_USUARI.csv` (un àudio per fila) i `resultats_30pc_USUARI_resum.csv` (per model i per condició, durada, idioma i tot junt: WER per àudio i de corpus, CER, errors, buides, bucles, MTRA, BERTScore i RTF). Amb `--sortida` es pot triar un altre fitxer. Les proves amb `--limit` porten `_limitN` al nom i no sobreescriuen l'experiment complet.

El CSV es desa cada 25 lots. Si l'execució mor a mitges, n'hi ha prou de tornar a llançar la mateixa ordre: les transcripcions fetes es conserven i només es transcriuen els àudios que falten.

Seguiment amb TensorBoard mentre s'executa:

```bash
tensorboard --logdir /srv/lab/resultats/logs_USUARI --port 6006
```

### Entrenament amb LoRA

`entrenar.py` afina Whisper (per defecte large-v3) amb LoRA: entrena uns 15 milions de paràmetres nous (r = 32) i deixa congelats els 1.543 milions del model. Les dades es parteixen per diàleg (90% entrenament, 5% validació, 5% prova), amb totes les condicions de soroll de cada frase al mateix conjunt, i només s'entrena amb àudios de fins a 30 s.

```bash
python entrenar.py                   # 30% del corpus (per defecte)
python entrenar.py --max_passos 20   # prova ràpida
```

L'adaptador i la partició es desen a `/srv/lab/resultats/lora_30pc_hospital_USUARI/`. Cada `--valida_cada` passos es transcriu una mostra fixa de validació: l'adaptador que es desa és el del millor WER de validació entre els passos que no tenen més hipòtesis buides que el model de partida ni més del doble de bucles (`seleccio.json`; totes les validacions a `validacio.jsonl` i l'ordre exacta a `protocol.json`). Cada `--desa_cada` passos es desa un punt de control a la subcarpeta `darrer`: si l'execució mor, la mateixa ordre reprèn exactament on era.

Per comparar el model afinat amb l'original sobre les mateixes converses de prova:

```bash
D=/srv/lab/resultats/lora_30pc_hospital_USUARI
python main.py --models large-v3 --split $D/split.json
python main.py --models large-v3 --split $D/split.json --adaptador $D/adaptador
```

A TensorBoard, `Loss/train` i `Loss/val` mostren l'aprenentatge a cada època, `Entrenament/*` la loss, el learning rate i el temps restant pas a pas, i `Validacio/*` el WER, les buides i els bucles de cada validació.

### Experiments de la memòria

Les ordres de cada experiment són a [`MANUAL.md`](MANUAL.md). Els camins (`/srv/lab/...`, `/opt/...`) són els del servidor del laboratori on es van fer; en un altre ordinador s'han de canviar pels propis.

### Dades

El corpus principal és [MedDialog-Audio](https://huggingface.co/datasets/aline-gassenn/MedDialog-Audio). Cada programa treballa a partir d'un índex CSV amb, com a mínim, les columnes `fitxer`, `dialeg`, `parlant`, `condicio`, `durada_s` i `transcripcio`, i `idioma` si no és anglès. Els índexs de les dades en català i de les proves d'oblit es van preparar a part i no formen part d'aquest repositori.

---

*A partir d’aquí, el document reprodueix la memòria final del projecte.*

## 1. INTRODUCCIÓ

### 1.1 Motivació

Un estudi fet a l’Hospital Clínic de Barcelona sobre com perceben metges i pacients la seva relació durant la visita assenyala que els pacients la perceben més distant i menys empàtica que els metges [\[1\]](#ref-1). Sovint aquesta distància es deu al fet que el metge està pendent de registrar la conversa als sistemes d'informació [\[2\]](#ref-2), i això li resta empatia i contacte visual amb el pacient.

Aquest projecte neix d'aquesta preocupació, que ens afecta a tots en un àmbit tan sensible com la salut. Un sistema que transcrigui automàticament les converses entre metge i pacient pot reduir la càrrega de documentació clínica i alliberar els professionals de la feina burocràtica de registrar la informació.

Tanmateix, les consultes sovint tenen lloc en entorns amb soroll hospitalari (alarmes, portes, altres converses, equips, professionals que entren i surten, interlocutors que parlen alhora, etc.), i aquest soroll fa baixar la precisió dels models actuals de reconeixement de la parla (ASR). En aquest projecte estudiem com afecta el soroll i si adaptar un model preentrenat, Whisper d'OpenAI [\[3\]](#ref-3), amb la tècnica LoRA en millora la transcripció. Per avaluar-ho fem servir tant mètriques generals de transcripció com mètriques més adaptades al context clínic, que mesuren si els termes mèdics es transcriuen correctament.

Els resultats obtinguts confirmen el que s’esperava inicialment. En anglès mèdic amb soroll d’hospital, el model adaptat redueix l’error de transcripció de paraules (WER) del 3,41% del model original al 2,01%. Aquesta reducció representa un 41% menys. Si ho avaluem per categoria de soroll, les converses amb el soroll més fort (60%) redueixen el WER del 6,44% al 3,85%. Pel que fa al català, on el model original s’equivocava més, el WER de validació baixa del 12,08% al 3,21% amb el millor model, que parteix d’un Whisper ja afinat en català. A més, la versió més lleugera del model (*large-v3-turbo*), que és la que s’utilitza per al prototip de transcripció, transcriu en un portàtil sense GPU dedicada, transcrivint finestres de 20 segons – mostra un text provisional als 10 s i el definitiu als 20 s – mentre segueix escoltant el nou àudio que es va generant.

### 1.2 Hipòtesi i objectius

El punt de partida, o dit en altres paraules, la **hipòtesi** inicial es centrava en atendre si és possible millorar la precisió de la transcripció de converses en entorns amb soroll de fons, a través de l’aplicació de tècniques de *fine-tuning* sobre un model ASR preentrenat.

El procés de desenvolupament del projecte, per tant, tenia un objectiu clar: utilitzar un conjunt de dades de converses mèdiques i avaluar les mètriques a partir de l’adaptació d’un model ASR a aquest àmbit de recerca. No obstant, amb el positivisme dels resultats inicials, vam decidir definir un marc més enllà del projecte, amb quatre objectius clau que ens portessin a crear un prototip d’un transcriptor automàtic:

1.  **Soroll de l’hospital:** el model ha de ser capaç de transcriure converses amb soroll hospitalari de fons, millorant els resultats dels models base.

2.  **Llenguatge:** els conjunts de dades disponibles en fonts obertes van ser un factor determinant en la decisió de l’idioma escollit per al model. Inicialment, ens vam decantar per un conjunt de converses mèdiques en anglès i, més endavant, pensant en el context hospitalari en què ens trobem, en vam voler fer una adaptació, també, al català, perquè funcionés amb els dos idiomes.

3.  **Inferència des del portàtil:** poder executar el transcriptor des de portàtils locals del propi hospital, sense necessitat de servidor ni de grans targetes de memòria.

4.  **Temps real:** que la transcripció es pogués realitzar a mesura que es parla, amb la màxima simultaneïtat possible, tenint en compte les limitacions de capacitat dels portàtils.

### 1.3 Fases del projecte

Alineant els objectius al període de temps del projecte es defineix un diagrama de Gantt per garantir el compliment dels objectius dins dels terminis esperats:

<p align="center"><img src="img/figura-01-gantt.png" alt="Diagrama de Gantt original de les diferents fases del projecte organitzat pels objectius principals definits dins el marc temporal." width="85%"></p>

***Figura 1.*** Diagrama de Gantt original de les diferents fases del projecte organitzat pels objectius principals definits dins el marc temporal.

El procés s’ha aproximat prou al presentat a l’últim punt de control (*Critical Review*). No obstant, hi ha hagut un desenvolupament intercalat entre els punts 2 i 3, per a la creació de models capaços de transcriure en català i l’optimització dels hiperparàmetres.

En l’entrenament de models amb l’adaptador LoRA es va realitzar una petita prova amb dades en català i es va identificar un indici d’oblit (*catastrophic forgetting*). Com que un dels objectius principals del projecte és que el model entengui el català, es van seguir entrenant models en català i tots els experiments per a l’optimització dels hiperparàmetres es van realitzar sobre dades en català. En tenir els millors resultats per a un conjunt de valors, es va prosseguir amb trobar els millors models català i anglès sempre utilitzant els resultats trobats en aquesta fase d’optimització.

L’avaluació oficial del *catastrophic forgetting* es va moure al final per a poder comparar totes les versions dels models Whisper sense entrenar i amb el millor adaptador.

### 1.4 Estructura del document

El present document pretén concentrar els experiments més destacats i determinants que s’han realitzat en totes les fases del projecte, i que justifiquen les accions següents que s’han pres. Aquestes accions es basen en un marc de referència (secció 2. MARC DE REFERÈNCIA), és a dir, en unes decisions inicials realitzades pels membres de l’equip i alineades amb el supervisor.

## 2. MARC DE REFERÈNCIA

El projecte es recolza, inicialment, en els passos definits en dos articles ([\[4\]](#ref-4), [\[5\]](#ref-5)), principalment, així com en un exemple de codi públic [\[6\]](#ref-6). De la combinació dels resultats exposats en aquestes fonts, juntament amb l’experiència i guia del supervisor, i l’entorn de treball en què volíem poder aplicar el prototip, surten quatre punts que han guiat el treball.

#### PUNT 1: DADES MÈDIQUES DE VEU PÚBLIQUES

Per qüestions de privacitat i seguretat del pacient, gairebé no existeixen corpus públics de converses clíniques. Gassenn et al. [\[4\]](#ref-4) proposen una alternativa: l’ús de MedDialog-Audio [\[7\]](#ref-7), un corpus sintètic que conté 10.534 diàlegs mèdics en anglès i llegits en veus sintètiques. A aquests àudios se’ls afegeix, posteriorment, soroll blanc i soroll real d’hospital a diversos nivells. En el banc de proves de l’article, el model Whisper és l’arquitectura més robusta, mentre que wav2vec 2.0 [\[8\]](#ref-8) es degrada molt en augmentar el soroll de fons. Aquest corpus és la base del present projecte.

#### PUNT 2: WHISPER (OPENAI) ÉS ROBUST I MULTILINGÜE

El model de Whisper [\[3\]](#ref-3) s’entrena amb 680.000 hores d’àudio extretes d’Internet en múltiples idiomes. Aquesta gran diversitat ja el fa certament robust al soroll i útil sense cap ajust. Es presenten diverses mides segons el nombre de paràmetres: del *tiny* (39 M) al *large-v3* (1.550 M).

Whisper és un model *encoder-decoder* basat en *Transformers* [\[3\]](#ref-3). L’article fa servir a propòsit una arquitectura estàndard, perquè la millora s’atribueixi a les dades i no al disseny del model.

L’àudio s’ha de remostrejar a 16 kHz i es converteix en un espectrograma log-Mel de 80 canals, sempre fragmentat en finestres de 30 segons. Aleshores:

- El **codificador** el processa amb dues capes convolucionals i una pila de blocs *Transformer*, cadascun amb autoatenció i xarxa densa, i en construeix una representació.

- El **descodificador** escriu el text paraula a paraula: té en compte el que ja ha escrit (autoatenció) i la representació de l’àudio (atenció creuada).

Els àudios més llargs de 30 segons es transcriuen en mode *long-form*, és a dir, el model avança per finestres consecutives de 30 s i utilitza marques temporals per saber per on ha de continuar.

Unes paraules (*tokens*) especials al principi de la seqüència li indiquen l’idioma, la tasca (transcriure o traduir) i si ha d’escriure marques de temps, de manera que un sol model pot fer diverses tasques.

S’entrena en múltiples idiomes per a predir directament el text a partir de l’àudio.

En totes les mides, el codificador i descodificador tenen el mateix nombre de blocs: des de 4 en el *tiny* fins a 32 en el *large*. Les versions *large-v3* i *turbo* són posteriors a l’article original [\[3\]](#ref-3). Segons les fitxes dels models [\[9\]](#ref-9), [\[10\]](#ref-10), *large-v3* manté les mateixes capes però amb 128 bandes Mel i moltes més dades d’entrenament. Per contra, *turbo* és igual que *large-v3* amb el descodificador reduït de 32 a 4 blocs. El codificador queda intacte, però com que el descodificador s’executa una vegada per cada paraula generada, el model resulta molt més ràpid a canvi d’una pèrdua petita de la qualitat.

A nivell d’estructura, cada bloc del *Transformer* té dos mòduls que són importants per a LoRA:

- L’**atenció** amb quatre matrius lineals: **q** (consulta), **k** (clau), **v** (valor) i **out** (sortida)

- I les matrius *forward* (xarxa densa), **fc1** i **fc2** que transformen la informació de cada posició

#### PUNT 3: ADAPTACIÓ D’UN MODEL PREENTRENAT AMB POCS PARÀMETRES

Entrenar un model sencer de 1.550 M de paràmetres no és viable amb els recursos de què disposem. No obstant, amb l’ús de LoRA, el model original queda congelat i només s’entrenen dues matrius petites al costat de cada matriu escollida.

LoRA (*Low-Rank* Adaptation) [\[5\]](#ref-5) parteix d’una observació: l’adaptació que cal fer als pesos d’un model per a executar una nova tasca es pot representar amb poques dimensions. Per aquesta raó, en lloc de modificar la matriu de pesos, aquesta tècnica afegeix al costat de cada matriu de pesos W dues noves matrius més petites, que denominem A i B, de rang *r*.

En la fase de *train,* W no es modifica i només aprenen A i B. En acabar, l’adaptador es pot sumar als pesos originals i, per tant, el model resultant manté la mida i la velocitat de l’original (**Figura 2**).

<p align="center"><img src="img/figura-02-lora.png" alt="Funcionament de LoRA: els pesos preentrenats W queden congelats i només s’entrenen les matrius A i B, de rang r." width="85%"></p>

***Figura 2.*** Funcionament de LoRA: els pesos preentrenats W queden congelats i només s’entrenen les matrius A i B, de rang *r*.

Aquesta idea té tres avantatges:

- Es redueix molt el nombre de paràmetres que s’entrenen

- L’adaptació és lineal: en acabar l’entrenament, el producte B·A es pot sumar als pesos originals. El model resultant, per tant, té la mateixa mida i la mateixa velocitat que l’original, sense cap retard afegit en el moment de fer servir el model.

- Mentre no es fusioni, l’adaptador es pot desactivar o substituir per un altre, de manera que un mateix model base pot tenir diversos adaptadors per a tasques o idiomes diferents.

Podem aplicar LoRA a qualsevol matriu lineal d’un model *Transformer*, tant de l’atenció com de la xarxa densa. Com més matrius adaptem i més gran és el rang r, més capacitat té l’adaptador, però també s’han d’entrenar més paràmetres.

#### PUNT 4: RISC D’ESPECIALITZACIÓ DEL MODEL

L’aplicació de tècniques de *fine-tuning* pot fer que el model aprengui patrons propis d’un conjunt de dades i que després no acabi generalitzant. Per exemple, en el nostre cas, si especialitzem el model en l’anglès mèdic, pot perdre la capacitat en altres idiomes o dominis. Aquest factor és el que es coneix com a *catastrophic forgetting*, i avaluar-lo ha format part d’aquest procés.

## 3. METODOLOGIA

En aquesta secció descrivim tot l’espectre de tècniques que hem seguit: la *pipeline* general, les dades utilitzades, els models, la tècnica d’adaptació, l’avaluació dels resultats i l’arquitectura del prototip de transcriptor final.

Els valors concrets de cada configuració, i les decisions derivades d’aquests experiments, es representen a la secció **4. RESULTATS**.

### 3.1 PIPELINE GENERAL

El projecte s’estructura en cinc fases que componen un procés únic (**Figura 3**). S’inicia amb la preparació de les dades, seguida de l’avaluació dels models base, sense adaptació per a la tasca específica que volem abordar. Aquest primer bloc estableix la línia base, és a dir, el control que volem superar.

A continuació, la proposta consisteix en una tercera fase d’adaptació, amb l’ús d’alguna tècnica de *fine-tuning*, acompanyada amb l’optimització dels hiperparàmetres que la integren.

Cada model adaptat s’avalua amb un grup de mètriques de l’àmbit de la transcripció, però també del vocabulari mèdic i de la velocitat de transcripció. Els resultats de cada avaluació es converteixen en una nova línia base per a l’arquitectura de l’entrenament següent.

Finalment, el millor model és el que s’utilitza per a integrar dins del prototip de transcriptor que funcioni en un portàtil.

<p align="center"><img src="img/figura-03-pipeline.png" alt="Pipeline global del projecte. L’avaluació de cada experiment retroalimenta l’adaptació fins a arribar al model òptim que s’integra al prototip final." width="85%"></p>

***Figura 3.*** Pipeline global del projecte. L’avaluació de cada experiment retroalimenta l’adaptació fins a arribar al model òptim que s’integra al prototip final.

### 3.2 DADES

Per al projecte s’han utilitzat diferents *corpus* segons les necessitats de cada fase.

#### 3.2.1 MedDialog-Audio

Per tal de resoldre el primer objectiu del projecte, millorar la transcripció en un entorn amb soroll hospitalari, hem utilitzat el *corpus* de MedDialog-Audio [\[7\]](#ref-7). Aquest conjunt està compost per 147.476 àudios en set condicions diferents. Es tracta de diàlegs mèdics, que s’han verbalitzat amb veus sintètiques i sobre els quals s’han afegit diferents condicions de soroll:

- Àudio net (o00) que es correspon amb la síntesi de les converses de manera artificial.

- Soroll blanc, en diferents percentatges

- Soroll d’hospital real al 20, 40 i 60% (b20, b40 i b60, respectivament).

Per limitacions de temps i recursos vam decidir centrar el projecte en els diàlegs nets, que ens servirien com a grup de control, i els àudios amb soroll d’hospital, que es correspondrien amb el cas més realista.

Cada conversa (diàleg) està fragmentada en diversos fitxers d’àudios. Si un tros d’una mateixa conversa apareix a l’entrenament i un altre a la prova, el model podria “memoritzar-la” (*data leakage*) i mostrar resultats massa optimistes i no realistes. Per aquesta raó, la partició (*train* *– validation – test*) es fa per diàleg i amb la llavor fixa (42) perquè els resultats siguin reproduïbles. Així, tots els models s’avaluen amb el mateix conjunt de prova i són comparables entre si.

#### 3.2.2 *Corpus* en català i altres idiomes

No hem trobat que existeixi cap *corpus* públic de converses mèdiques en català amb àudio. Per aquesta raó, als models que inclouen el català combinem dos tipus de fonts:

- El **MedDialog-CA** és un *corpus* sintètic propi, generat per aquest projecte amb el mateix mètode que el MedDialog-Audio: les converses mèdiques en anglès es tradueixen al català i se sintetitzen amb les mateixes condicions de soroll.

- **Conjunts de veu real en català**, per tal d’introduir variabilitat de les veus humanes i el factor de parla espontània.

També fem servir conjunts en **anglès** i **castellà** per mesurar el *catastrophic forgetting* dels models en altres idiomes. A la **Taula 1** podem veure el recull dels àudios utilitzats.

| **CONJUNT** | **LLENGUA** | **CONTINGUT** | **FINALITAT** |
|---|---|---|---|
| **MedDialog-CA**<br>(propi) | Català | 10.534 diàlegs del MedDialog-Audio traduïts amb el traductor del projecte AINA [\[11\]](#ref-11) i llegits amb 16 veus sintètiques (Matxa [\[12\]](#ref-12), BSC) de 5 dialectes. Se li afegeixen les mateixes condicions de soroll d’hospital i s’aplica la mateixa partició. | Avaluació de *catastrophic forgetting* i reentrenament dels models amb l’idioma català. |
| **Common Voice 27.0 [\[13\]](#ref-13)** | Català | Frases llegides per voluntaris: es prioritzen les que tenen vocabulari de l’àmbit sanitari. | Entrenament i avaluació amb veu real |
| **ParlamentParla v3 [\[14\]](#ref-14)** | Català | Intervencions del Parlament de Catalunya (parla semiespontània). | Entrenament i avaluació amb veu real |
| **YouTube català [\[15\]](#ref-15)**<br>(Barcelona Supercomputing Center) | Català | Parla espontània de vídeos. El *subset* de *test* està transcrit a mà. | Entrenament i avaluació amb parla espontània |
| **FLEURS [\[16\]](#ref-16)** | Anglès<br>Català<br>Castellà | Frases de Viquipèdia llegides | Entrenament de models intermedis i avaluació |
| **Ordres de veu**<br>(propi) | Català | Ordres per al transcriptor, soles o enganxades a un tros de conversa. Llegides amb 16 veus diferents i amb soroll hospitalari | Entrenament i avaluació de reconeixement d’ordres |
| **VoxPopuli [\[17\]](#ref-17)** | Anglès<br>Castellà | Intervencions del Parlament Europeu | Avaluació de *catastrophic forgetting* |
| **LibriSpeech [\[18\]](#ref-18) i AMI [\[19\]](#ref-19)** | Anglès | Audiollibres i reunions | Avaluació de *catastrophic forgetting* per a diàlegs en anglès fora de l’àmbit mèdic |

***Taula 1.*** Conjunt de dades en català i altres idiomes, juntament amb la seva finalitat d’ús.

### 3.3 MODELS

El model base del projecte és Whisper, tal i com s’ha descrit al segon punt de la secció **2. Marc de referència**. L’elecció del model ve suggerida per la literatura i, sobretot, pels resultats obtinguts per Gassenn et al. [\[4\]](#ref-4).

Whisper es publica a Hugging Face en diverses mides que difereixen en el nombre de capes i en l’amplada (**Taula 2**) i, per tant, en el rang de precisió i de velocitat:

- ***Large-v3,*** el model que ha guiat el projecte principalment, perquè resulta el més precís i el que s’adapta a la majoria dels experiments.

- ***Turbo,*** que conserva el mateix codificador que *large-v3* amb un descodificador molt més petit (4 capes). L’avaluem com a alternativa ràpida per al prototip.

- ***Tiny, small*** i ***medium,*** per entendre com varia l’error i la velocitat amb la mida de cada model

- ***Base,*** només a la línia base, perquè és el que s’utilitza de referència a l’article [\[4\]](#ref-4).

| **MODEL** | **CAPES (*encoder / decoder*)** | **PARÀMETRES** |
|---|---|---|
| **Tiny** | 4 / 4 | 39 M |
| **Base** | 6 / 6 | 74 M |
| **Small** | 12 / 12 | 244 M |
| **Medium** | 24 / 24 | 769 M |
| **Large-v3** | 32 / 32 | 1.550 M |
| **Large-v3-turbo<br> model del prototip* | 32 / 4 | 809 M |

***Taula 2.*** Mides publicades del model Whisper d’OpenAI que s’han utilitzat per al projecte.

Per als models en català, realitzem experiments amb altres models: un Whisper *large-v3* que un projecte públic ja havia afinat en català [\[20\]](#ref-20), [\[21\]](#ref-21). En tenir la mateixa estructura que *large-v3*, hi podem aplicar l’adaptador de la mateixa manera.

Com a models de comparació per a la línia base també executem **wav2vec 2.0 [\[8\]](#ref-8)** i **HuBERT [\[22\]](#ref-22)**, els mateixos que l’article de referència [\[4\]](#ref-4). Són models acústics que aprenen representacions de la parla a partir de l’àudio sense etiquetar i que després s’ajusten per transcriure amb una capa CTC, sense un descodificador que generi el text.

### 3.4 ADAPTACIÓ AMB LoRA

Per adaptar Whisper fem servir LoRA [\[5\]](#ref-5) (tercer punt de la secció **2. Marc de referència**) amb la implementació de la llibreria PEFT de Hugging Face [\[23\]](#ref-23). El model base queda congelat i l’adaptador s’entrena sobre les matrius lineals del model que es descriuen a la **Figura 4**.

En finalitzar l’entrenament, l’adaptador escollit es fusiona amb els pesos del model, de manera que es pot avaluar i convertir al format del prototip com si fos un model original.

<p align="center"><img src="img/figura-04-lora-moduls.png" alt="LoRA i les diferents combinacions de mòduls on aplicar aquest adaptador." width="85%"></p>

***Figura 4.*** LoRA i les diferents combinacions de mòduls on aplicar aquest adaptador.

#### 3.4.1 ON S’APLICA

Cada bloc de *Transformer* de Whisper té quatre matrius lineals d’atenció (*q, k, v* i *out*) i dues a la xarxa densa (*fc1* i *fc2*). Tal com es pot observar a la **Figura 4**, es poden aplicar les matrius LoRA a diferents mòduls. Plantegem tres configuracions diferents: la primera només adapta q i v; a la segona, s’hi afegeixen k i *out*; i finalment, s’aplica a totes, incloses *fc1* i *fc2*. Adaptar només els mòduls d’atenció canvia a què posa l’atenció el model. No obstant, si s’afegeixen els mòduls de la xarxa densa el nou model canvia la manera com transforma la informació. Això li dona més capacitat per aprendre nou vocabulari mèdic i altres idiomes, a canvi d’entrenar més paràmetres.

#### 3.4.2 HIPERPARÀMETRES I ESTRATÈGIA D’OPTIMITZACIÓ

Els hiperparàmetres principals de l’entrenament són el rang *r* i el factor alpha, que determinen la capacitat de l’adaptador; el *dropout*; les matrius on aplicar-lo; la taxa d’aprenentatge i el planificador; la mida del lot i el nombre de passos a l’entrenament.

L’estratègia s’ha dividit en dues fases. Els primers experiments, orientats a testejar l’entorn i els models, parteixen dels valors d’exemple de PEFT [\[6\]](#ref-6). Després, els hiperparàmetres s’optimitzen amb la llibreria Optuna [\[24\]](#ref-24), que proposa diferents combinacions dins d’uns rangs de valors i atura les proves poc prometedores. La cerca dels valors òptims comença amb uns dominis més amplis que es van acotant progressivament.

### 3.5 AVALUACIÓ

L’avaluació de tots els models es fa seguint la mateixa estratègia. L’adaptador es valida periòdicament transcrivint un conjunt fix d’àudios, i s’escull el punt de l’entrenament amb el millor WER de validació. El subconjunt de prova només s’utilitza per a mesurar el model escollit, però mai per triar.

Els models resultants es comparen seguint les mètriques de la **Taula 3.**

| **MÈTRICA**                 | **QUÈ MESURA**                                                                                                                                    |
|-----------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| **WER** (principal)         | Percentatge de paraules mal transcrites: substitucions, omissions i insercions dividides pel nombre de paraules de la referència.                 |
| **CER**                     | El mateix que el WER, però per caràcters.                                                                                                         |
| **MTRA [\[4\]](#ref-4)**              | Proporció de termes mèdics de la referència que surten ben escrits a la transcripció, amb llistes pròpies de termes en anglès, castellà i català. |
| **BERTScore [\[4\]](#ref-4), [\[25\]](#ref-25)** | Semblança de sentit entre la transcripció i el text correcte (de 0 a 1).                                                                          |
| **RTF**                     | Temps de càlcul dividit per la durada de l'àudio. Per sota d'1, el sistema transcriu més ràpid que el temps real.                                 |

***Taula 3.*** Mètriques d'avaluació.

Per a mesurar el *catastrophic forgetting*, els models adaptats a l’anglès mèdic s’avaluen també en català, castellà i anglès no mèdic, i els resultats es comparen amb el model sense adaptar.

La velocitat de transcripció (RTF) es comprova tant al servidor emprat com als portàtils d’ús diari.

### 3.6 ARQUITECTURA DEL TRANSCRIPTOR

L’objectiu principal del prototip és que funcioni en un portàtil corrent, sense GPU dedicada ni connexió, perquè les converses mèdiques no hagin de sortir de l’equip. Per això no es fan servir les llibreries d’entrenament:

- L’adaptador es fusiona amb el model i el model es converteix al format de **whisper.cpp**, que es correspon a una implementació en C++ optimitzada per a la CPU. Aquesta conversió va ser publicada el 2022 per Georgi Gerganov [\[26\]](#ref-26) i consisteix a implementar des de zero la part d’inferència del model. Les operacions amb tensors les fa ggml, una llibreria de C, i l’arquitectura del codificador i descodificador està escrita en C++. Així, no depèn de cap altra llibreria, i aprofita les instruccions vectorials del processador i reparteix el càlcul entre diversos fils, de manera que el model es pot executar en CPU a una velocitat raonable.

Per a preparar-lo, s’ha hagut de: (a) fusionar l’adaptador amb els pesos del *turbo* de manera que queda un model Whisper normal, (b) convertir-lo al format GGML, un fitxer binari que conté els pesos, hiperparàmetres i vocabulari, i (c) quantitzar-lo. Al prototip, whisper.cpp es compila com una biblioteca dinàmica (DLL) que el programa en Python crida mitjançant ctypes, i el model es carrega una sola vegada per sessió.

- Quantitzar vol dir que els pesos es guarden amb menys bits per a reduir-ne la mida i el temps de càlcul. Els pesos d’un model entrenat es guarden en coma flotant de 16 o 32 bits. Amb la quantització, els pesos es reparteixen en blocs petits i per a cada un es guarda una escala, i cada pes s’arrodoneix a l’enter més proper dins del rang que permeten els bits disponibles. A l’hora de calcular, el pes es reconstrueix de manera aproximada multiplicant l’enter per l’escala del bloc. Gràcies a fer-ho d’aquesta manera i al fet que l’escala no ajusti la matriu sencera, sinó el bloc, l’error d’arrodoniment acaba sent petit.

Aquesta tècnica té diversos avantatges: (a) el fitxer ocupa menys espai, (b) el model necessita menys memòria RAM i (c) la inferència en CPU és més ràpida, perquè el que més limita la velocitat és el temps que es triga a portar els pesos de la memòria al processador. El format escollit és Q5_K de la família “k-quants” de GGML [\[27\]](#ref-27).

L’àudio enregistrat pel micròfon també s’ha de dividir en finestres que se solapen lleugerament, per tal de no perdre paraules a les unions. Després, s’eliminen les paraules repetides en aquestes finestres consecutives (**Figura 5**). La captura de veu, la inferència i la interfície treballen per separat: mentre el model transcriu un fragment, el micròfon continua gravant el diàleg.

Per tal de reduir l’espera, el sistema pot mostrar primer un text provisional amb una finestra curta i, finalment, substituir-lo pel text definitiu, que ha estat calculat amb més context.

<p align="center"><img src="img/figura-05-transcriptor.png" alt="Arquitectura del transcriptor: captura, segmentació, inferència i interfície treballen en fils separats." width="85%"></p>

***Figura 5.*** Arquitectura del transcriptor: captura, segmentació, inferència i interfície treballen en fils separats.

La següent taula mostra les eines empleades per a desenvolupar el prototip:

| **ELEMENT**             | **EINA**                        | **FUNCIÓ**                                                                        |
|-------------------------|---------------------------------|-----------------------------------------------------------------------------------|
| **Inferència**          | whisper.cpp (format GGML)       | Transcripció nativa en CPU, sense *PyTorch*                                       |
| **Quantització**        | Formats de pesos de pocs bits   | Reduir la mida del model i el temps de càlcul                                     |
| **Connexió amb Python** | Biblioteca C++ (DLL) i *ctypes* | Cridar la inferència nativa des de la interfície                                  |
| **Captura d'àudio**     | *SoundDevice* i *SoundFile*     | Llegir del micròfon o de fitxers de prova amb el mateix codi                      |
| **Interfície**          | *Tkinter*                       | Interfície lleugera sense dependències addicionals                                |
| **Monitoratge**         | *psutil*                        | Mostrar l'ús de CPU i RAM i comprovar els requisits de l'equip                    |
| **Distribució**         | *PyInstaller* i ZIP portable    | Executar el programa sense instal·lar Python; el model queda fora de l'executable |

***Taula 4.*** Elements del prototip de transcriptor.

### 3.7 ENTORN DE TREBALL

Els entrenaments i les avaluacions es realitzen des d’un servidor amb una targeta gràfica NVIDIA RTX A5000 de 24 GB. Les proves de velocitat i el prototip s’executen en dos portàtils: un amb GPU integrada (Intel Core Ultra 7 255H) i un altre sense GPU dedicada (AMD Ryzen 5 PRO 6650U amb 16 GB de RAM). Aquesta última configuració és l’estàndard d’un ordinador comú al nostre camp de treball i, per tant, on hauria de poder fer-se servir el transcriptor.

## 4. RESULTATS

Els experiments s’agrupen en deu blocs, seguint l’ordre d’execució. Cada bloc, per tant, pot resumir múltiples proves, que anomenarem seguint una nomenclatura de codis EXX, on XX és un nombre de dues xifres. Aquests codis segueixen la numeració interna de totes les proves del projecte i no coincideixen amb el número de l’experiment (per exemple, la cerca d’hiperparàmetres de l’Experiment 5 és la prova E46).

### 4.1 CONDICIONS INICIALS

La següent taula recull la configuració inicial del projecte:

| **Element** | **Elecció** | **Motiu** |
|---|---|---|
| **Dataset** | MedDialog-Audio (Hugging Face): 84.272 àudios, 10.534 diàlegs, 545,8 h | Únic corpus públic de converses mèdiques amb soroll d'hospital |
| **Condicions** | Net (o00) i soroll d'hospital al 20, 40 i 60 % (b20, b40, b60) | El soroll blanc es descarta: no representa un hospital real |
| **Idioma inicial** | Anglès | No hi ha cap corpus mèdic públic amb àudio en català |
| **Partició** | 90 / 5 / 5 per diàleg (llavor 42) | Una conversa té diversos àudios: s'evita que surti alhora a l'entrenament i a la prova (*data* *leakage*) |
| **Model** | Whisper: tiny, small, medium, large-v3 i large-v3-turbo | El més robust al *benchmark* dels articles, multilingüe i recomanat pel supervisor |
| **Adaptació<br>(*fine-tuning*)** | LoRA (PEFT) | Inviable entrenar un model de 1.550 M de paràmetres en una sola GPU |
| **Hiperparàmetres inicials** | r 32, alpha 64, q_proj i v_proj, dropout 0,05, LR 1e-3 | Exemple int8_training de PEFT (referència [\[6\]](#ref-6)) |
| **Criteri de selecció** | Sempre pel millor WER de validació i, en segon lloc, velocitat | La prova no es fa servir mai per triar |

***Taula 5.*** Decisions inicials per al projecte i preparació de l’entorn per a la viabilitat del desenvolupament.

### 4.2 EXPERIMENTS

En aquesta secció presentem una agrupació de totes les proves que s’han realitzat en una seqüència de 10 experiments, incloent els passos per arribar al model final, així com la construcció del prototip del transcriptor. La **Figura 6** resumeix en un diagrama els diferents experiments:

<p align="center"><img src="img/figura-06-experiments.png" alt="Diagrama dels grups d’experiments i justificació del següent pas a cada fase." width="85%"></p>

***Figura 6.*** Diagrama dels grups d’experiments i justificació del següent pas a cada fase.

#### 4.2.1 EXPERIMENT 1. MODEL DE CONTROL I COMPARACIÓ DE MODELS

**HIPÒTESI**

Whisper large-v3 serà el model més precís i robust al soroll: a l’article del MedDialog-Audio [\[4\]](#ref-4), fins i tot el Whisper base és més robust que wav2vec 2.0 i HuBERT.

**CONFIGURACIÓ**

La idea és corroborar els resultats de Gassenn et al. [\[4\]](#ref-4) i confirmar la robustesa del model Whisper. Per aquesta raó, comparem quatre models sense adaptar: Whisper base, Whisper large-v3, wav2vec 2.0 i HuBERT.

Inicialment fem servir mostres creixents del *corpus* (781 àudios, el 10% i el 30%) i finalment el *corpus* sencer. Cal destacar que el conjunt de MedDialog té 147.476 àudios en set condicions diferents; després de descartar el soroll blanc ens quedem amb 84.272, de 10.534 diàlegs en 545,8 hores. La partició es fa 90/5/5 per diàleg, amb la llavor a 42. Per tant, es reserven 4.216 àudios (527 diàlegs) per al conjunt de *test*, que es mantindrà per a la resta de models entrenats en anglès (**Figura 7**).

<p align="center"><img src="img/figura-07-particio.png" alt="Del corpus complet a la partició per diàleg que es fa servir a tots els models entrenats amb MedDialog-Audio en anglès." width="85%"></p>

***Figura 7.*** Del corpus complet a la partició per diàleg que es fa servir a tots els models entrenats amb MedDialog-Audio en anglès.

**RESULTATS I INTERPRETACIÓ**

A la **Figura 8** es pot interpretar com el model wav2vec 2.0 (CTC) sembla el menys robust en totes les condicions, especialment amb soroll. Per contra, els dos models Whisper són els més robustos.

A la prova amb el 10% del *corpus,* el model large-v3 va tornar un 11,4% de WER. Revisant aquest valor tan alt, vam identificar un error en el nostre codi: s’estava tallant cada àudio als primers 30 s i normalitzava el text de manera massa simple. Per exemple: “10” i “ten” ho comptabilitzava com a error. En 16 àudios llargs, transcriure’ls sencers va fer baixar el WER del 27,1% al 5,1%.

Corregit aquest error, la diferència entre els models és evident (**Figura 8**). Executats amb el 30% de les dades*,* large-v3 retorna un 1,96% en net i un 6,49% amb soroll b60. Mentrestant, Whisper base està per sobre amb un 4,45% i un 22,35% respectivament; wav2vec 2.0 puja fins a gairebé el 50%. Sobre el *corpus* sencer, large-v3 fa un 3,59%, resultant de l’1,97% en net i un 6,56% amb el percentatge més alt de soroll (b60).

<p align="center"><img src="img/figura-08-models-soroll.png" alt="WER dels quatre models sense adaptar, segons el nivell de soroll d'hospital amb el 30% del corpus." width="85%"></p>

***Figura 8.*** WER dels quatre models sense adaptar, segons el nivell de soroll d'hospital amb el 30% del *corpus*.

Amb la partició definitiva també comparem les mides del Whisper sense adaptar, inclosa la versió simplificada del *large-v3*, el ***turbo*** (**Figura 9**). Veiem que l’error disminueix amb la mida del model, però augmenta amb el soroll. A diferència de les altres mides, el *turbo* sense adaptar queda molt a prop del *large-v3* i, a més, transcriu gairebé el doble de ràpid (RTF, al servidor amb GPU, de 0,0069 davant del 0,0122 del *large-v3*).

<p align="center"><img src="img/figura-09-mides-sense-adaptar.png" alt="Mides de Whisper sense adaptar amb la prova definitiva: a) WER segons el nivell de soroll d'hospital; b) WER total i velocitat (RTF) al servidor." width="85%"></p>

***Figura 9.*** Mides de Whisper sense adaptar amb la prova definitiva: a) WER segons el nivell de soroll d'hospital; b) WER total i velocitat (RTF) al servidor.

La robustesa del Whisper *large-v3* té sentit si tenim en compte com s’ha entrenat: gran *corpus* d’àudio real, amb múltiples sorolls i condicions d’enregistrament i un descodificador que actua com a model de llenguatge i que ajuda a completar les paraules que amb l’àudio queden poc clares. Els models de Facebook, en canvi, s’han entrenat amb audiollibres llegits i transcriuen so a so, sense context lingüístic. Per aquesta raó, fallen més amb el soroll i amb els termes mèdics.

El soroll de fons triplica l’error probablement perquè els sons de fons ocupen les mateixes freqüències que estem tractant de transcriure. Respecte al *turbo*, queda gairebé al nivell del *large-v3* ja que es conserva tot el bloc del codificador sencer, que és la part responsable d’“escoltar” l’àudio. En canvi, la reducció de capes del descodificador es nota sobretot amb soroll fort, quan el model ha de deduir més paraules a partir del context.

**CONCLUSIONS**

Large-v3 és el model de treball si només es valora en termes de mètrica WER. El soroll és el factor que més afecta: amb b60 l’error es multiplica per més de tres. El *turbo* és gairebé tan precís com el *large-v3* i quasi el doble de ràpid i, per tant, és bon candidat per al prototip de transcriptor.

#### 4.2.2 EXPERIMENT 2. PRIMER ENTRENAMENT AMB LoRA (DIVERGÈNCIA)

**HIPÒTESI**

Adaptar large-v3 amb LoRA i utilitzar els valors de l'exemple de PEFT [\[6\]](#ref-6) reduirà l'error de transcripció.

**CONFIGURACIÓ**

Se segueix la configuració més comuna, que consisteix a aplicar LoRA a les matrius *q* i *v*. Com a condicions inicials, s’assigna *r* = 32, *alpha* = 64, el *dropout* = 0,05 i la *learning rate* (LR) = 1·10<sup>-3</sup>. Com a optimitzador s’utilitza AdamW, un planificador lineal amb un 10% d’escalfament, un lot efectiu de 16 i 3.450 passos.

En aquest experiment només agafem un 30% de les dades.

**RESULTATS I INTERPRETACIÓ**

La pèrdua (*los*s) es dispara entre els passos 330 i 350 i ja no es recupera (**Figura 10**). Es pot observar que el model adaptat genera text sense cap relació amb l’àudio: el WER de prova passa del 3,28% al 144,87%.

Es descarten altres causes d’aquesta divergència: la fusió de pesos, la precisió numèrica (FP16 i FP32), les dades, les etiquetes i la partició. Totes eren correctes.

Per tant, es decideix repetir l’entrenament amb una LR cent vegades més petita (1·10<sup>-5</sup>). Els resultats són estables i la validació baixa del 2,58% al 2,24%.

A la **Figura 10** es pot observar que la ruptura es produeix just abans que l’escalfament arribi a la LR màxima: mentre la LR és petita, la pèrdua disminueix amb normalitat, però en acostar-se a 1·10<sup>-3</sup> el model es desestabilitza en només 10 passos. En avaluar-ho, s’observa que l’adaptador modifica els pesos en una magnitud comparable respecte dels originals (mediana del canvi relatiu de 0,94). Per tant, LoRA ja no estava adaptant el model original, sinó que el desplaçava completament, fent que el model perdés bona part del que ja havia après.

Aquest experiment també justifica l’ús del WER per a seleccionar el model òptim: la pèrdua es calcula donant al model la paraula correcta a cada pas; en canvi, el WER mesura el text que genera tot sol, on un error es pot anar propagant.

<p align="center"><img src="img/figura-10-divergencia.png" alt="Primer entrenament amb LoRA: a) pèrdua d'entrenament amb la taxa de l'exemple de PEFT (1·10⁻³) i amb una taxa cent vegades més petita (1·10⁻⁵); b) WER del model original, comparat " width="85%"></p>

***Figura 10.*** Primer entrenament amb LoRA: **a)** pèrdua d'entrenament amb la taxa de l'exemple de PEFT (1·10⁻³) i amb una taxa cent vegades més petita (1·10⁻⁵); **b)** WER del model original, comparat amb el dels adaptadors amb dos valors diferents de LR.

**CONCLUSIONS**

La *learning rate* de l’exemple seguit era massa alta per a la nostra tasca. A partir d’aquí desem el punt de control a cada validació i fem les eleccions per WER, no per pèrdua, perquè les dues mesures no sempre van juntes.

#### 4.2.3 EXPERIMENT 3. BUCLES DE REPETICIÓ I GUARDIÀ

**HIPÒTESI**

Un adaptador entrenat amb totes les dades millorarà els resultats obtinguts per als àudios curts i llargs.

**CONFIGURACIÓ**

S’actualitza la configuració del model: es manté LoRA a les matrius *q* i *v*. Com a condicions inicials, s’assigna *r* = 32, *alpha* = 64, el *dropout* = 0,05 i la *learning rate* (LR) es baixa a 1·10<sup>-5</sup>. S’executen 11.259 passos (en tres èpoques) amb una partició del conjunt de dades 90/5/5.

S’entrenen 15,7 M de paràmetres, l’1% del model, amb 7,6 GB de memòria GPU. El *test* s’avalua amb 4.216 àudios.

**RESULTATS I INTERPRETACIÓ**

El WER global baixa del 3,41% al 2,71% i els àudios curts milloren un 28%. No obstant, els llargs empitjoren, passant del 3,61% al 3,79%.

Aquesta diferència és deguda a l’aparició dels bucles: el model repeteix una mateixa frase diverses vegades. Aquest fenomen probablement es deu al fet que el model està entrenat en mode *long-form* (marques de temps) mentre que l’adaptador s’ha entrenat sense. Es proven diferents tècniques per a solucionar aquest error: cerca en feix, penalització de repeticions, reintent per temperatura i segmentació de l’àudio, però cap funciona.

A més, entrenar amb marques de temps ens empitjora els resultats (**Figura 11**).

<p align="center"><img src="img/figura-11-bucles.png" alt="Entrenament amb marques de temps (E39): els àudios curts milloren, però els llargs fan cada vegada més bucles." width="85%"></p>

***Figura 11.*** Entrenament amb marques de temps (E39): els àudios curts milloren, però els llargs fan cada vegada més bucles.

A la solució final no es toca l’entrenament: s’implementa un **“guardià”** que revisa cada transcripció i, si en detecta un bucle, torna a transcriure l’àudio amb el model original (**Figura 12**). El “guardià” va detectar correctament els 5 àudios problemàtics i no va afectar cap dels curts. Amb aquest afegit, el WER baixa al 2,44%. Utilitzant el servidor, aquesta nova configuració transcriu 27,2 h d’àudio en 22,7 minuts (E40).

<p align="center"><img src="img/figura-12-guardia.png" alt="Funcionament del “guardià” de bucles." width="85%"></p>

***Figura 12.*** Funcionament del “guardià” de bucles.

**CONCLUSIONS**

Cal traslladar, d’alguna manera, el concepte de *long-form* a l’adaptador per tal d’eliminar-ne els bucles. En aquest cas, ha funcionat aplicar el “guardià”, ja que els bucles són poc freqüents (cinc dels 940 àudios llargs) i fàcils de detectar, ja que s’identifiquen per les frases repetides.

El “guardià” és una solució vàlida en el moment de transcriure, però obliga a tenir dos models carregats. Per a seguir, voldríem tenir una arquitectura que eviti els bucles des del principi. Veurem com els reduïm a l’Experiment 7.

#### 4.2.4 EXPERIMENT 4. ADAPTACIÓ DELS MODELS AMB DADES EN CATALÀ

**HIPÒTESI**

Afegir dades en català a l’entrenament permetrà transcriure el català mèdic sense perdre gaire la capacitat de fer-ho en anglès.

**CONFIGURACIÓ**

En primer lloc, el model E36 sorgeix de continuar entrenant l’adaptador anglès (E35) amb FLEURS en català, castellà i anglès (7.690 àudios d’entrenament).

A partir d’aquest model E36, s’afegeixen noves dades en les tres combinacions següents:

- **Model E41:** converses mèdiques sintètiques de MedDialog-CA (28.450 àudios, 149,7 h)

- **Model E42:** veu real de Common Voice (28.450 àudios, 44,4 h)

- **Model E43:** les converses sintètiques de l’E41 i la mateixa quantitat de veu real, sobretot de Common Voice (56.900 àudios, 199,3 h)

Al damunt dels models s’hi fan proves amb el “guardià” i dos correctors de text (E45): un de diccionari i un altre que utilitza el model de llenguatge català Salamandra 7B [\[28\]](#ref-28) per escollir la paraula més probable.

L’avaluació dels models en la fase de prova es realitza sobre les següents dades:

- 4.216 àudios de MedDialog-CA

- Salut real: 514 fragments de Common Voice i del Parlament amb vocabulari de salut

- 711 àudios de YouTube

- 940 àudios del català de FLEURS

**RESULTATS I INTERPRETACIÓ**

L’adaptador anglès E35 ja empitjorava els resultats de *test* amb català de FLEURS (del 7,16% al 7,92%), un primer indici d’oblit (*catastrophic forgetting*). Amb el model E36 es recupera (6,79%) però perd part de la millora en anglès (2,98%).

Cap de les tres combinacions amb dades en català no guanya a totes les proves (**Taula 6**): cadascuna és la millor per al tipus de dades amb què s’ha fet l’entrenament i, en anglès, totes empitjoren respecte de l’adaptador E35 (2,71%).

| **MODEL**               | **MedDialog-CA** | **SALUT REAL** | **YOUTUBE** | **ANGLÈS (MedDialog)** |
|-------------------------|------------------|----------------|-------------|------------------------|
| **Original (large-v3)** | 11,50 %          | 13,27 %        | 16,09 %     | 3,41 %                 |
| **E41**                 | **7,27 %**       | 11,21 %        | 13,64 %     | 3,73 %                 |
| **E42**                 | 10,31 %          | **8,00 %**     | 13,98 %     | 3,07 %                 |
| **E43**                 | 8,62 %           | 8,36 %         | **10,95 %** | 3,57 %                 |

***Taula 6.*** Avaluació del WER per a les primeres proves de models entrenats amb àudios en català. En verd, el WER més baix de cada conjunt de prova en català.

L’aplicació de correctors tampoc millora significativament. Per exemple, E41 amb MedDialog-CA passa del 7,27% al 6,92% amb el guardià, al 6,59% amb el corrector de diccionari i al 6,30% amb el model de llenguatge, que va trigar 4,5 h a corregir una sola prova.

Amb els resultats obtinguts podem interpretar que el model aprèn l’estil de l’àudio a part de l’idioma. Un model que només s’entrena amb veus sintètiques no generalitza bé amb veus reals i a la inversa; per tant, barrejar-les dona un model més equilibrat.

La pèrdua de l’anglès pot justificar-se per la capacitat limitada de l’adaptador que, en aprendre català, reaprofita una part del que abans reservava per a l’anglès mèdic.

Pel que fa als correctors, funcionen sense escoltar l’àudio. En aquest cas poden arreglar paraules que no existeixen però no paraules reals mal transcrites. A més, deixar que el model de llenguatge escrigui el text lliurement empitjora molt els resultats (13,02%), perquè té una tendència a voler “millorar” frases que ja són correctes, un risc que no s’accepta en el context clínic.

**CONCLUSIONS**

La combinació de dades sintètiques i reals sobre el model E43 resulta la més robusta. Aquesta combinació és la que s’utilitza com a punt de partida per al pròxim experiment: cerca dels hiperparàmetres òptims. Els correctors els aturem perquè veurem que, amb la cerca dels hiperparàmetres, ja tindrem millores molt significatives.

#### 4.2.5 EXPERIMENT 5. OPTIMITZACIÓ DELS HIPERPARÀMETRES

**HIPÒTESI**

Els valors escollits dels hiperparàmetres (*learning* rate, el rang i les matrius adaptades) encara tenen marge per a poder millorar els resultats.

**CONFIGURACIÓ**

La cerca dels millors hiperparàmetres es fa amb la llibreria Optuna (E46) i s’estructura en tres fases, sempre utilitzant dades en català:

- **Fase I:** *learning rate,* rang, punt de partida i combinació de dades que donin el millor WER de validació en català

- **Fase II:** afinar la LR i el rang dins de l’espai que la fase I mostra millor

- **Fase III:** mòduls i regularització – comparar en quines matrius s’aplica l’adaptador, l’escalfament, el retall de gradient i el *dropout*

Es defineixen els següents dominis per a cada paràmetre: LR entre 1·10<sup>-5</sup> i 3·10<sup>-4</sup>; el rang de 16 a 128, dos punts de partida (el model original o l’adaptador E36), la proporció de dades sintètiques (30, 50 i 70%), les matrius adaptades, el *dropout* i el retall de gradient.

A la fase de validació inicial s’hi estaven incloent 1.001 àudios i al final es decideix excloure FLEURS del criteri de tria, perquè l’objectiu és transcriure visites mèdiques (parla espontània) i FLEURS, frases de la Viquipèdia llegides, és el conjunt menys semblant: les receptes que milloraven la resta de conjunts hi empitjoraven. Això ens estava desviant els resultats dels models entrenats per a aquesta tasca específica. Des d’aquesta decisió, el criteri es calcula amb 901 àudios.

**RESULTATS I INTERPRETACIÓ**

La LR explica gairebé tota la variació entre proves (**Figura 13a**) i el millor valor s’obté per a 1,44·10<sup>-4</sup>. La LR fixa la mida de cada actualització de l’adaptador: amb el mateix nombre de passos, l’1·10⁻⁵ que fèiem servir fins aleshores millora molt menys el model, mentre que els valors massa alts empitjoren el resultat (3·10⁻⁴) o fan divergir l’entrenament (1·10⁻³, Experiment 2).

De la **Figura 13b** observem que un rang de 128 és millor que un de 64, així com adaptar totes les matrius d’atenció i les capes lineals, reduint el WER al 3,78%. Les matrius d’atenció decideixen cap a on mira el model, mentre que la xarxa densa (*fc1* i *fc2*) guarda bona part del que el model sap del vocabulari i de la llengua. Per aprendre un idioma i un domini nous, com és el català mèdic en aquest cas, cal modificar també el que sap, i un rang més alt dona la capacitat per fer-ho.

La millor prova fa servir un 70% de dades sintètiques i, tot i que la proporció de dades pesa molt menys que la LR, suggereix que és important que l’entrenament s’assembli a la tasca final, converses mèdiques amb soroll, i que la veu real hi aporta varietat.

<p align="center"><img src="img/figura-13-cerca-hiperparametres.png" alt="Cerca d'hiperparàmetres (E46): a) WER de validació segons la LR a les fases 1 i 2; b) efecte del rang i de les matrius adaptades amb la mateixa taxa i el mateix nombre de passos." width="85%"></p>

***Figura 13.*** Cerca d'hiperparàmetres (E46): **a)** WER de validació segons la LR a les fases 1 i 2; **b)** efecte del rang i de les matrius adaptades amb la mateixa taxa i el mateix nombre de passos.

A la **Taula 7** es presenta un resum dels hiperparàmetres inicials seleccionats i els que s’han escollit a partir dels millors resultats de validació.

| **HIPERPARÀMETRE**      | **VALORS INICIALS (EXPERIMENT 2)** | **VALORS OPTIMITZATS**     |
|-------------------------|------------------------------------|----------------------------|
| **MATRIUS ADAPTADES**   | q,v                                | q,k,v,out,fc1,fc2          |
| **RANG r/alpha**        | 32/64                              | 128/256                    |
| **DROPOUT (LoRA)**      | 0,05                               | 0,05                       |
| **TAXA D’APRENENTATGE** | 1·10<sup>-3</sup> (divergeix)      | 1,44·10<sup>-4</sup>       |
| **OPTIMITZADOR**        | AdamW                              | AdamW                      |
| **PLANIFICADOR**        | Lineal, 10% d’escalfament          | Lineal, 10% d’escalfament  |
| **LOT EFECTIU**         | 16 (2x8)                           | 16 (8x2)                   |
| **PASSOS**              | 3.450                              | Fins a 10.000              |
| **VALIDACIÓ**           | Al final del *train*               | Cada 500 passos            |
| **TRIA DEL PUNT**       | L’últim                            | El millor WER de validació |

***Taula 7.*** Hiperparàmetres d'entrenament: comparativa entre els valors inicials del primer entrenament (Experiment 2) i els valors finals després de l'optimització amb Optuna (excepte els passos i el lot efectiu que no formen part de la cerca). Les matrius, el rang, l'alpha, el dropout i la LR d'aquest primer entrenament són els de l'exemple de PEFT.

**CONCLUSIONS**

Aquest experiment ha tingut diverses fases intermèdies i, en aquest document, simplifiquem els passos i es presenta la configuració amb millors resultats.

Agafem aquests valors optimitzats per a les diverses versions de models que es puguin entrenar d’ara en endavant. L’objectiu és clar: que els models funcionin el millor possible per a transcripció de converses en català.

#### 4.2.6 EXPERIMENT 6. MODEL DE PARTIDA I MILLOR MODEL EN CATALÀ

**HIPÒTESI**

Partir d’un model que conegui el català i entrenar més passos donarà el millor model català. A més, el *turbo* es podrà acostar a aquests resultats.

**CONFIGURACIÓ**

Agafem els valors optimitzats d’hiperparàmetres que hem trobat a l’Experiment 5 i els apliquem a tres models:

- ***large-v3* original,** el d’OpenAI, que s’ha entrenat amb múltiples idiomes, inclòs el català.

- ***turbo,*** la versió ràpida de l’anterior.

- **Whisper *large-v3*** que un projecte públic ja havia afinat prèviament en català. L’avantatge és que el model hauria de conèixer el català però no el vocabulari mèdic amb soroll d’hospital.

Com a referència, també es proven dos models públics, un per a llengües ibèriques [\[29\]](#ref-29) i un altre per al castellà [\[30\]](#ref-30), sense entrenar-los nosaltres (E55).

Les dades que utilitzem per a l’entrenament són: 40.213 àudios amb un 70% de converses sintètiques (a l’E56 s’hi afegeixen 1.320 àudios d’ordres de veu, fins a 41.533 àudios i 176,1 h):

- **MedDialog-CA:** 28.149 àudios

- **Common Voice:** 9.815 àudios

- **Parlament:** 1.515 àudios

- **YouTube:** 635 àudios

- **FLEURS:** 99 àudios

**RESULTATS I INTERPRETACIÓ**

A la **Taula 8** podem observar els resultats: cada columna representa un pas més i en files podem comparar els models de partida en igualtat de condicions.

| **MODEL DE PARTIDA** | **SENSE ENTRENAR** | **CAPES D’ATENCIÓ<br>(2.500 PASSOS)** | **TOTES LES CAPES (5.000 PASSOS)** | **TOTES LES CAPES<br>(10.000 PASSOS)** |
|---|---|---|---|---|
| ***Large-v3 original*** | 12,08% | 3,95% | 3,97% | - |
| **Whisper *large-v3* afinat en català (públic)** | 8,66% | 3,87% (E49) | 3,35% (E50) | **3,21%** (E56) |
| ***turbo*** | - | 4,93% (E48) | 4,55% | **3,86%** (E52 amb 8.500 passos) |
| **Model públic per a llengües ibèriques [\[29\]](#ref-29)** | 12,93% | - | - | - |

***Taula 8.*** Evolució dels models catalans (WER de validació sobre els 901 àudios definits a l’Experiment 5).

El model Whisper afinat en català pel projecte públic ja comença amb un 8,66% sense entrenar, mentre que el *large-v3* original ja està a un 12,08%, i acaba donant millors resultats. Al large-v3 original, en canvi, allargar l’entrenament amb totes les capes fins a 5.000 passos (3,97%) no millora el 3,78% que la mateixa configuració obtenia amb 2.500 passos a l’Experiment 5. El millor model català és l’E56, amb un WER de validació de 3,21%.

Aplicant LoRA a totes les capes, *turbo* (E52) arriba al 3,86% per 8.500 passos, molt a prop dels models grans. A 10.000 passos, el WER torna a pujar a 3,92%.  El model públic per a llengües ibèriques no s’hi acosta: és el millor en castellà (7,75%, davant del 8,91% del model de castellà), però a la prova de MedDialog-CA fa un WER de 19,20% (a la validació de la Taula 8, que també inclou veu real, un 12,93%) i no transcriu l’anglès (85,85%).

Quan el model de partida ja coneix el català, l’adaptador només ha d’afegir el vocabulari mèdic i la robustesa al soroll, una tasca que encaixa amb el tipus d’ajust per al qual està pensat LoRA. En canvi, en el model *large-v3* original, el mateix adaptador ha d’aprendre alhora l’idioma i el domini.

Els models públics externs confirmen que no n’hi ha prou amb conèixer bé un idioma: el model per a llengües ibèriques és bo per al castellà general, però no en les converses mèdiques amb soroll.

**CONCLUSIONS**

E56 (Whisper *large-v3* afinat en català amb 10.000 passos) és el millor model català. Per al prototip escollim E52, el *turbo* català, perquè és molt més ràpid.

#### 4.2.7 EXPERIMENT 7. MIDES DE MODEL I VELOCITAT DE TRANSCRIPCIÓ

**HIPÒTESI**

Els hiperparàmetres optimitzats milloraran els resultats sobre qualsevol mida de model Whisper i un model més petit pot oferir un bon equilibri entre error i velocitat de transcripció.

**CONFIGURACIÓ**

En primer lloc, apliquem els valors dels hiperparàmetres al model *large-v3* en anglès durant 5.000 passos (E53). Posteriorment, entrenem totes les mides del Whisper amb 10.000 passos i les avaluem amb el mateix subconjunt de dades de prova (4.216 àudios).

En aquestes condicions, el *large-v3* entrena uns 231 M de paràmetres (el 15% del model), mentre que a la configuració inicial se n’entrenaven 15,7 M. Els temps de transcripció es mesuren al servidor on s’han realitzat els entrenaments, amb els models en 16 bits, i a un portàtil, amb els models convertits a pesos de 8 bits (E65).

**RESULTATS I INTERPRETACIÓ**

El model E53 és el primer adaptador que millora els àudios llargs sense la necessitat del guardià: rebaixem el WER d’aquests àudios del 3,79% de l’E35 al 2,41%. Amb 10.000 passos, totes les mides milloren entre un 37% i un 52% (**Figura 14** i **Taula 9**).

El millor resultat dels models en anglès és el *large-v3* adaptat, amb un 2,01%, i a la prova només té un bucle (una seqüència de cinc paraules que surt tres o més vegades i que la referència no té), contra els 6 del model original. Per tant, per a aquest model el guardià deixa de ser imprescindible.

Podem observar a la **Figura 14** que la millora relativa en els models petits és més gran perquè els models grans, com el *large-v3*, ja són més robustos i tenen menys marge de millora. És interessant observar que el model small adaptat ja té millors resultats que el *large-v3* sense adaptar. Aquesta observació probablement indica que, per a aquesta tasca, adaptar el model al domini aporta més que augmentar-ne la mida.

<p align="center"><img src="img/figura-14-mides-lora.png" alt="WER a la prova d'anglès de les cinc mides, sense adaptar i amb els valors dels hiperparàmetres de l’Experiment 5." width="85%"></p>

***Figura 14.*** WER a la prova d'anglès de les cinc mides, sense adaptar i amb els valors dels hiperparàmetres de l’Experiment 5.

| **MODEL** | **PARÀMETRES** | **WER ORIGINAL** | **WER AMB LoRA** | **RTF SERVIDOR (GPU)** | **RTF PORTÀTIL<br>(GPU)** |
|---|---|---|---|---|---|
| **tiny** | 39 M | 16,28 % | 7,87 % | 0,0038 | 0,028 |
| **small** | 244 M | 6,28 % | 3,13 % | 0,0056 | 0,069 |
| **medium** | 769 M | 4,58 % | 2,66 % | 0,0095 | 0,123 |
| **turbo** | 809 M | 3,90 % | **2,45 %** | **0,0069** | **0,048** |
| **large-v3** | 1.550 M | 3,41 % | **2,01 %** | 0,0122 | 0,161 |

***Taula 9.*** Error i velocitat de les cinc mides (prova d'anglès; RTF al servidor amb els models originals en 16 bits, sobre els 4.216 àudios, i a un portàtil amb GPU integrada amb els models adaptats i pesos de 8 bits, sobre 80 àudios de la prova). En verd, els valors rellevants a comparar. Cal indicar que les proves al portàtil no es corresponen al mateix portàtil que s’ha utilitzat als Experiments del prototip de transcriptor.

Per completar l’anàlisi, la **Taula 10** recull les altres mètriques d’avaluació per a les cinc mides del model Whisper, abans i després d’adaptar-les. Així podem comprovar si, la millora del WER, també es veu reflectida en l’error per caràcters, termes mèdics i en el sentit de la transcripció.

| **MODEL**           | **CER** | **MTRA** | **BERTScore (\*100)** |
|---------------------|---------|----------|-----------------------|
| **tiny**            | 9,61%   | 87,5%    | 96,34                 |
| **tiny + LoRA**     | 4,67%   | 95,6%    | 98,05                 |
| **small**           | 3,85%   | 95,5%    | 98,45                 |
| **small + LoRA**    | 1,93%   | 98,5%    | 99,21                 |
| **medium**          | 3,11%   | 97,0%    | 98,89                 |
| **medium + LoRA**   | 1,71%   | 98,5%    | 99,38                 |
| **turbo**           | 2,51%   | 97,4%    | 99,01                 |
| **turbo + LoRA**    | 1,53%   | 98,8%    | 99,43                 |
| **large-v3**        | 2,18%   | 97,8%    | 99,16                 |
| **large-v3 + LoRA** | 1,25%   | 99,0%    | 99,53                 |

***Taula 10.*** CER, MTRA i BERTScore de les cinc mides del Whisper, sense adaptar i amb LoRA (prova d’anglès amb els 4.216 àudios).

De la taula podem veure que el CER és sempre més baix que el WER, aproximadament un 60% del seu valor. Això indica que molts errors són petits: una paraula amb una sola lletra equivocada compta com un error sencer al WER, però al CER només com un caràcter. La millora amb LoRA és gairebé la mateixa en les dues mètriques: el CER baixa entre un 39% (*turbo*) i un 51% (*tiny*), molt a prop de la reducció del WER d’entre un 37% i un 52%.

L’MTRA és la mètrica més rellevant en el context clínic, ja que mesura quina proporció dels termes mèdics de la referència apareix ben escrit a la transcripció. Tots els models adaptats superen el 95% i, les mides a partir de l’*small* se situen entre el 98,5 i el 99%. Podem observar que es repeteix, de nou, el patró amb el WER: el model *small* adaptat reconeix més termes mèdics que el *large-v3* sense adaptar. Amb això reforcem la idea que adaptar el model al domini és més important que fer-lo gran i que, una part important de la millora, consisteix precisament en aprendre el vocabulari mèdic.

El BERTScore és alt en tots els casos, probablement perquè la majoria d’errors no canvien el significat global de la conversa i, a més, aquesta mètrica és poc sensible als errors que més importen en medicina: canviar una negació o una dosi altera completament el sentit clínic, però gairebé no modifica la semblança global entre dues frases. Per aquest motiu, en aquest projecte, WER i MTRA serien les mètriques de referència.

Si saltem a la velocitat dels models, tot i tenir més paràmetres, el model *turbo* és molt més ràpid que el *medium*, ja que el seu descodificador només té quatre capes. A la **Figura 15** es pot observar la comparativa entre velocitat de transcripció i WER des d’un portàtil amb GPU integrada vs. CPU:

<p align="center"><img src="img/figura-15-velocitat-portatil.png" alt="Velocitat i error al portàtil: el turbo amb GPU integrada és el punt més ràpid dels que tenen menys error." width="85%"></p>

***Figura 15.*** Velocitat i error al portàtil: el turbo amb GPU integrada és el punt més ràpid dels que tenen menys error.

La velocitat del *turbo* s’explica per com es genera el text i, en reduir les capes del descodificador de 32 a 4 blocs, s’estalvia la major part del càlcul. El cost es nota sobretot amb soroll fort: 5,06% del *turbo* davant del 3,85% del *large-v3*. El descodificador ha de deduir més paraules a partir del context i, en tenir menys blocs, té menys capacitat per fer-ho.

Amb la combinació final d’hiperparàmetres, els bucles del large-v3 baixen de 6 a 1 a la prova, però els del turbo no (de 5 a 6), i no n’hem trobat la causa. Una hipòtesi és que, amb més capacitat i adaptant la xarxa densa, l’adaptador s’ajusta a les dades sense alterar tant el comportament de les marques de temps.

**CONCLUSIONS**

Posant a la balança l’error i la velocitat de transcripció, escollim el model *turbo*: fa 0,4 punts més d’error que el *large-v3* però al portàtil és tres vegades més ràpid. És el sacrifici que assumim per tal de poder crear el prototip en temps real.

#### 4.2.8 EXPERIMENT 8. CATASTROPHIC FORGETTING

**HIPÒTESI**

Els adaptadors entrenats només en anglès mèdic poden fer que el model oblidi altres idiomes.

**CONFIGURACIÓ**

Agafem les cinc mides amb el seu millor adaptador en anglès, i les avaluem en català (107 àudios de Common Voice, Parlament i YouTube) i en castellà (74 àudios de VoxPopuli). També avaluem l’anglès genèric amb 2.000 àudios de LibriSpeech, VoxPopuli i AMI.

**RESULTATS**

Els models mitjans i grans perden precisió en català (**Taula 11**) i el *turbo* és el que perd més, amb diferència. Els models petits (*tiny* i *small*) són els únics dos que, amb l’adaptador anglès, milloren en català.

| **MODEL** | **MODEL ORIGINAL<br>(SENSE ADAPTAR)** | **MODEL AMB<br>ADAPTADOR ANGLÈS** |
|---|---|---|
| **tiny** | 121,5 % | 106,7 % |
| **small** | 86,2 % | 42,5 % |
| **medium** | 20,2 % | 29,6 % |
| **large-v3** | 16,3 % | 20,0 % |
| ***turbo*** | 16,2 % | **55,5 %** |

***Taula 11.*** WER en provar àudios en català abans i després d'adaptar cada model a l'anglès mèdic.

Que el model *turbo* perdi més que el *large-v3* és coherent amb el fet que el descodificador és molt més petit, té menys capacitat de reserva i el mateix adaptador en modifica una proporció més gran. Per al castellà, s’identifica pèrdua en la qualitat dels resultats per als models més petits i per al medium (del 5,73% al 9,15%), mentre que per al large-v3 i el *turbo* el WER millora en el model amb adaptador en anglès (per al *large-v3* passem del 10,30% al 7,53%). Aquests valors no són comparables amb el català, ja que els conjunts de dades amb què s’han avaluat són diferents i, a més, el model Whisper ha estat entrenat amb dades en castellà d’un volum sis cops més gran que el català.

En avaluar la pèrdua en la tasca de transcripció d’anglès genèric, observem que el model *large-v3* empitjora un 23% relatiu (del 8,76% al 10,81%), mentre que el primer adaptador, que només tocava les matrius *q* i *v* (E35), no perdia (8,39%). Aquí podem observar una relació clara amb la mida de l’adaptador: mentre només s’adapten les dues matrius de l’E35, el model no oblida, però l’aplicació de LoRA a totes les capes especialitza més el model i n’esborra més coneixement.

L’oblit (*catastrophic forgetting*) és el preu d’especialitzar el model: l’adaptador reaprofita part de la capacitat del model que fins al moment feia servir per a altres idiomes. Per tant, tenim un compromís entre especialització i generalització.

**CONCLUSIONS**

Observem que es produeix *catastrophic forgetting* i és especialment notable al *turbo*. Això confirma que el model que utilitzem al prototip ha d’haver estat entrenat amb dades en català, com és el cas del model E52 que obtenim al final de l’Experiment 6. Cal tenir en compte que l’avaluació es fa sobre una mostra petita (181 àudios en català i castellà).

#### 4.2.9 EXPERIMENT 9. PROTOTIP DEL TRANSCRIPTOR (VERSIÓ 1)

**HIPÒTESI**

El model *turbo* català (E52), quantitzat, pot transcriure en temps gairebé real en un portàtil sense GPU dedicada.

**CONFIGURACIÓ**

E52 convertit a whisper.cpp i quantitzat a Q5_K (pesos de 5 bits amb escala i mínim per bloc, uns 5,5 bits per pes de mitjana; 547 MiB), executat en CPU amb 10 fils al Ryzen 5 PRO 6650U. L’àudio es captura a 16 kHz i en mono, i es transcriu en finestres de 5 s que se solapen 1 s (una inferència cada 4 s). Un filtre d’energia (RMS de 0,008) evita processar fragments gairebé en silenci.

Es limita una cua a 3 fragments per evitar que la feina s’acumuli. Finalment, es crea una interfície que permet realitzar les accions d’iniciar, aturar i copiar el text transcrit.

**RESULTATS I INTERPRETACIÓ**

Amb 8 bits el model va massa lent i amb menys de 5 bits perd qualitat, per aquesta raó s’escull la configuració Q5_K. Cada finestra de 5 s es transcriu en 3,82 s de mitjana, és a dir, amb un RTF de 0,76 (\<1). Just a temps respecte al pas de 4 s.

Comparem tres tècniques diferents per eliminar les paraules repetides entre finestres (**Taula 12**) utilitzant sis àudios de prova.

| **MÈTODE** | **WER** | **OBSERVACIÓ** |
|---|---|---|
| **Exacta**<br>(escollida) | 20,55 % | Elimina només coincidències exactes entre finestres |
| **Difusa** | 15,25 % | Millor WER, però esborra informació clínica |
| **Per marques de temps** | 23,40 % | Les marques de temps no són fiables |

***Taula 12.*** Deduplicació a la versió 1 (sis gravacions de prova).

El programa resultant es pot distribuir amb un ZIP portable de 559 MiB que funciona sense la necessitat d’instal·lar Python.

Interpretant els resultats, cal tenir en compte que els models de Whisper s’entrenen amb fragments de 30 segons i, per tant, una finestra de 5 s els dona massa poc context: frases tallades, paraules partides a les unions i poca informació per a desfer les ambigüitats. A més, cada unió entre finestres representa una oportunitat d’error, ja que les paraules de solapament s’han de fusionar.

La comparació entre els mètodes de deduplicació mostra també una limitació del WER: tracta totes les paraules igual. La deduplicació difusa obté el millor WER però en canvi, es comprova que esborra informació clínica rellevant. En un context mèdic, perdre una negació o una dosi és més greu que tenir una paraula de més.

**CONCLUSIÓ**

La primera versió demostra que el sistema és viable en un equip modest, però amb un WER del 20,55% la transcripció no és prou fiable per a un ús en context clínic. Mantenim la deduplicació exacta tot i que el WER sigui més alt, perquè preferim no perdre informació clínica. Les finestres curtes donen poc context al model i aquesta és la motivació per a generar la línia de millora de la versió 2.

#### 4.2.10 EXPERIMENT 10. PROTOTIP DEL TRANSCRIPTOR (VERSIÓ 2)

**HIPÒTESI**

Donar més context al model (context complet del codificador i finestres més llargues) pot millorar la precisió sense perdre l’aproximació al temps real. A més, mostrar un text provisional compensarà l’espera.

**CONFIGURACIÓ**

Utilitzem el mateix model E52 i el mateix portàtil. Executem vuit proves curtes – amb nomenclatura EXP01 a EXP08 – a més d’una prova de *streaming* continu (PS01). La precisió la mesurem amb les mateixes sis gravacions, de 123 segons i 292 paraules; el *streaming,* amb un fitxer de 180 s i amb el micròfon.

**RESULTATS I INTERPRETACIÓ**

Al primer experiment (EXP01), fer servir el context complet del codificador baixa el WER del 20,55% al 16,78% però cada inferència tarda molt més. El canvi decisiu és la durada de la finestra (EXP02 i EXP03 – **Taula 13**): amb 20 s el WER baixa a l’1,03% i el càlcul total es redueix, perquè cal fer menys inferències. Amb finestres més llargues, n’hi ha prou amb la deduplicació exacta.

| **FINESTRA** | **WER SENSE DEDUPLICAR** | **WER AMB DEDUPLICACIÓ EXACTA** | **RTF**  |
|--------------|--------------------------|---------------------------------|----------|
| **5 s**      | 27,74 %                  | 16,78 %                         | 1,54     |
| **10 s**     | 11,30 %                  | 4,11 %                          | 0,83     |
| **15 s**     | 6,85 %                   | 5,82 %                          | 0,59     |
| **20 s**     | 4,11 %                   | **1,03 %**                      | **0,45** |
| **25 s**     | 2,40 %                   | 1,03 %                          | 0,37     |

***Taula 13.*** WER i velocitat segons la durada de la finestra, aplicada a les 6 gravacions. En verd, els resultats òptims a les condicions del prototip. Les finestres de 25 s no redueixen l’error respecte a les de 20 s, la millora en la velocitat de transcripció no és necessària i les finestres més llargues obliguen a esperar més en el temps de transcripció.

Una finestra de 20 s, però, obliga a esperar gairebé mig minut abans de veure el primer text. Per resoldre-ho, a l’EXP05, el sistema transcriu primer els 10 primers segons i ho mostra en gris com a text provisional (**Figura 16, a la dreta)**; quan té la finestra de 20 s, el substitueix pel text definitiu en color negre (**Taula 14**).

| **INDICADOR**                      | **NOMÉS FINESTRA DE 20 S** | **PROVISIONAL 10 S + DEFINITIU 20 S** |
|------------------------------------|----------------------------|---------------------------------------|
| **Primer text**                    | ~26 s                      | 16,3 s                                |
| **Interval entre actualitzacions** | ~19 s                      | 9,4 s                                 |
| **RTF**                            | 0,45                       | 0,69                                  |

***Taula 14.*** Transcripció progressiva (fitxer de 180 s).

La resta de proves estan encarades a fer el sistema més robust. La captura contínua amb el micròfon real no perd àudio (PS01). Les cues ja no descarten fragments: en cas que l’equip no doni l’abast, el sistema s’atura i ho notifica. El nombre de fils s’adapta a cada equip (el 75% dels processadors lògics) i, abans de començar, el programa comprova si l’equip compleix tots els requisits (EXP06).

<p align="center"><img src="img/figura-16a-interficie.png" alt="Interfície de la versió 2 del transcriptor amb la finestra de requisits" width="49%"> <img src="img/figura-16b-transcripcio.png" alt="Exemple de transcripció amb text consolidat i provisional" width="49%"></p>

***Figura 16.* Programa de la versió 2 del prototip ASR.** A l’esquerra, interfície de visualització del transcriptor amb finestra que llista els requisits per a garantir el funcionament. A la dreta, exemple d’una transcripció de veu: en negre, el text consolidat; en gris i cursiva, el text provisional.

Amb 9 fils, el RTF és de 0,69, la CPU s’ocupa en un 54% de mitjana i el procés fa servir 789 MiB de RAM. La detecció de veu per interlocutor amb un segon model (EXP04) es va ajornar. La interfície final (EXP07) mostra el temps de gravació, l’ús de CPU i RAM i permet copiar i desar el text, i el ZIP portable final ocupa 560 MiB (EXP08).

La **Taula 15** compara les dues versions de prototip:

| **ASPECTE**                 | **VERSIÓ 1**                         | **VERSIÓ 2**                                                                    |
|-----------------------------|--------------------------------------|---------------------------------------------------------------------------------|
| **Finestra**                | 5 s, solapament 1 s                  | Provisional 10 s + definitiva 20 s, solapament 1 s                              |
| **Context del codificador** | Reduït                               | Complet                                                                         |
| **WER (sis gravacions)**    | 20,55 %                              | 1,03 %                                                                          |
| **RTF**                     | 0,76                                 | 0,69                                                                            |
| **Fils de càlcul**          | 10, fixos                            | 75 % dels disponibles                                                           |
| **Cues**                    | Màxim 3 fragments; es descarta àudio | Sense descartar àudio; avís de sobrecàrrega                                     |
| **Interfície**              | Iniciar, aturar, copiar              | Text provisional i definitiu, CPU i RAM, desar en TXT, comprovació de requisits |
| **Distribució**             | ZIP de 559 MiB                       | ZIP de 560 MiB                                                                  |

***Taula 15.*** Comparació de les dues versions del prototip.

Allargar la finestra apropa l’ús del model a les condicions amb què s’ha entrenat i li dona prou context per entendre frases senceres. També redueix el nombre d’unions i, per tant, els errors de deduplicació. Que el temps total també baixi té una explicació: amb el context complet, el codificador processa sempre l’equivalent a 30 s d’àudio, sigui quina sigui la durada real de la finestra, de manera que moltes finestres curtes costen més que poques finestres llargues. El text provisional és un compromís entre latència i precisió: afegeix càlcul però manté el sistema per sota del temps real i fa que l’usuari vegi text abans. Cal recordar, però, que l’1,03% surt de només sis gravacions: és un resultat prometedor però no una mesura definitiva de la precisió del prototip.

**CONCLUSIÓ**

Sense necessitat de canviar el model, la versió 2 disminueix molt l’error, gràcies a les finestres més llargues. Continua treballant més ràpid que el temps real en un portàtil sense GPU dedicada, i tot el processament és local i sense connexió, cosa que afavoreix la confidencialitat.

## 5. RESUM DE LA CONFIGURACIÓ FINAL

La **Taula 16** resumeix la configuració final després d’haver passat per totes les fases i experiments, juntament amb la justificació de cada decisió.

| **ELEMENT** | **CONFIGURACIÓ FINAL** | **JUSTIFICACIÓ** |
|---|---|---|
| **Dades en anglès** | **MedDialog-Audio**<br>net i amb soroll d'hospital;<br>partició 90/5/5 per diàleg | **Exp. 1:** evita la fuga de dades i permet comparar tots els models amb la mateixa prova |
| **Dades en català** | 40.213 àudios (171,8 h),<br>70 % de MedDialog-CA i la resta de veu real; l'E56 hi afegeix 1.320 àudios d'ordres de veu (41.533 àudios, 176,1 h) | **Exp. 4 i 5:** la barreja és la més equilibrada i la millor prova de la cerca fa servir un 70 % de sintètic |
| **Recepta LoRA** | Totes les capes lineals (q, k, v, out, fc1, fc2)<br>r = 128, alpha = 256, dropout = 0,05 | **Exp. 5:** adaptar més matrius i amb més rang redueix l'error |
| **Entrenament** | LR 1,44·10<sup>-4</sup>, 10 % d'escalfament, fins a 10.000 passos; tria pel millor WER de validació | **Exp. 2, 5 i 7:** amb 1·10<sup>-3</sup> divergeix; més passos milloren |
| **Guardià de bucles** | No imprescindible al large-v3 | **Exp. 3 i 7:** amb la recepta final (optimització dels hiperparàmetres), el large-v3 passa de 6 bucles a 1 a la prova; el turbo no millora (de 5 a 6) |
| **Correctors de text** | Descartats | **Exp. 4:** poca millora i molt lents |
| **Millor model en anglès** | *large-v3* + LoRA (E58): 2,01 % de WER | **Exp. 7:** −41 % respecte al model original |
| **Millor model en català** | Whisper afinat en català + LoRA, 10.000 passos (E56): 3,21 % de validació | **Exp. 6:** el punt de partida en català és el que més pesa |
| **Model del prototip** | *Turbo* + LoRA en català (E52): 3,86 % de validació | **Exp. 6, 7 i 8:** més de tres vegades més ràpid i no oblida el català |
| **Format del model** | whisper.cpp, quantització Q5_K (547 MiB), en CPU | **Exp. 9:** 8 bits era massa lent i menys de 5 bits perdia qualitat |
| **Segmentació** | Text provisional amb 10 s i definitiu amb 20 s, solapament d'1 s, deduplicació exacta | **Exp. 9 i 10:** les finestres de 20 s donen l'1,03 % de WER i el text provisional redueix l'espera |
| **Recursos** | 75 % dels processadors lògics; mínim 8 processadors i 8 GB de RAM (recomanat 12 i 16 GB) | **Exp. 10:** RTF de 0,69 i 789 MiB de RAM al portàtil de prova |

***Taula 16.*** Configuració final del projecte i justificació de cada decisió.

En conjunt, hem mantingut la mateixa “recepta” de l’adaptador per a totes les mides i idiomes, i el que es modifica en cada cas és el model de partida i les dades utilitzades per a entrenar-lo. Per al prototip, hem prioritzat la velocitat (*turbo*) per sobre del mínim error (*large-v3*), i a la part del sistema, la durada de les finestres ha estat el factor amb més impacte sobre la precisió.

## 6. DISCUSSIÓ

Els resultats confirmen la hipòtesi inicial. Adaptar Whisper amb LoRA redueix l’error de transcripció amb soroll d’hospital per a totes les mides del model, entre un 37% i un 52%, i la millora és més gran precisament on més costa transcriure. Agafant l’exemple del model *large-v3,* el WER passa d’un 6,44% al 3,85% amb el soroll més fort (60%). Un altre punt destacable és que adaptar el model al domini mèdic aporta més que fer-lo més gran, ja que el model *small* (3,13%) adaptat supera el *large-v3* sense adaptar (3,41%).

Podem confirmar que s’han assolit tots els objectius plantejats en el projecte: millorar la transcripció amb soroll, que el model funcioni en català i anglès, que s’executi sense GPU dedicada i que sigui en temps real. Pel que fa a aquest últim punt, tot i que es transcriu més ràpid del que es parla, el primer text no apareix fins al cap de 16 segons.

Ens hem trobat amb dos problemes principals: la divergència del primer entrenament, que s’ha resolt millorant la manera d’entrenar, i els bucles de repetició dels àudios llargs. Els canvis en la descodificació, correctors de text i el “guardià” de bucles han donat millores petites o parcials, mentre que ajustar la LR, que explica gairebé tota la variació de la cerca d’hiperparàmetres, i adaptar més capes del model han tingut un impacte més gran i han reduït els bucles del large-v3 (de 6 a 1 a la prova), però no els del turbo (de 5 a 6), sense que n’hàgim trobat la causa.

També hem confirmat que especialitzar el model té un cost. La “recepta” que més millora l’idioma d’entrenament és també la que més fa oblidar el català i l’anglès general, i l’efecte és especialment notori al turbo, que té un descodificador petit, tot i que no afecta igual tots els models ni tots els idiomes (amb l’adaptador anglès, el large-v3 i el turbo milloren en castellà, i el tiny i el small, en català). Per aquest motiu, un sol adaptador entrenat amb un idioma no serveix per a tots els idiomes i el prototip fa servir un model entrenat amb dades en català. En aquest cas, amb la mateixa recepta, partir d’un model que ja coneixia el català ha donat millors resultats que partir del large-v3 original.

Al prototip, les decisions del sistema han pesat tant com el model. Basant-nos en les 6 gravacions (292 paraules), amb el mateix model, passar de finestres de 5 s a finestres de 20 s, amb el context complet del codificador, ha reduït el WER de 20,55% a 1,03%. Això és un error en 3 paraules. El compromís entre velocitat i precisió s’ha gestionat a tres nivells: escollint *turbo*, quantitzant el model i mostrant un text provisional abans del definitiu. A més, tot el processament es fa en local per afavorir la confidencialitat de les dades dels pacients.

Aquests resultats s’han de valorar amb prudència. Les converses de MedDialog-Audio i de MedDialog-CA són llegides per veus sintètiques – 8 i 16 veus, respectivament. Els subconjunts de prova tenen àudios i diàlegs que són nous, és a dir, no hi ha fuga de dades, però sí que aquests fragments són llegits per les mateixes veus sintètiques que l’entrenament. Per tant, no es mesura el comportament amb parlants nous, i part de la millora podria ser adaptació a aquestes veus. A més, la “recepta” s’ha trobat amb *large-v3* i dades en català i s’ha reutilitzat per a la resta de models. Es tracta, per tant, de resultats de desenvolupament que caldria confirmar amb converses mèdiques reals.

## 7. CONCLUSIÓ

Aquest projecte ha demostrat que és possible millorar de manera clara la transcripció automàtica de converses mèdiques en un entorn sorollós adaptant un model preentrenat. Whisper *large-v3* ja era el model més robust al soroll d’hospital, però el soroll fort encara en triplicava l’error. Amb LoRA, aplicat a totes les capes lineals del model, amb un rang de 128 i una LR ben ajustada, l’error es redueix en totes les mides del model.

Per a un ús en temps real, el model *turbo* ofereix el millor equilibri entre precisió i velocitat: perd uns quatre dècims de WER respecte al *large-v3*, però és més de tres vegades més ràpid al portàtil. En català, combinar converses mèdiques sintètiques amb veu real i partir d’un model que ja coneixia l’idioma ha permès obtenir un bon model de català mèdic. A més, hem vist que especialitzar el model en un idioma li pot fer oblidar els altres, sobretot amb hiperparàmetres més agressius i amb el turbo, tot i que no passa amb tots els models ni amb tots els idiomes.

Finalment, el prototip demostra que es pot transcriure en català, en local i en temps gairebé real en un portàtil sense GPU dedicada. En conjunt, la idea és viable tècnicament. Com a pròxims passos, s’hauria de fer una validació amb converses reals, perquè el sistema pugui contribuir a l’objectiu que va motivar el projecte: que el professional es pugui centrar en el pacient i no en el registre de la conversa.

## 8. TREBALL FUTUR

Els resultats trobats en aquest projecte demostren que la idea és viable però que encara queda un llarg recorregut perquè el seu ús clínic real sigui factible. A continuació, presentem punts que caldria treballar en el futur.

### 8.1 VALIDACIÓ AMB DADES REALS

Tots els diàlegs que s’han utilitzat per obtenir els resultats han estat creats amb veus sintètiques o amb veus reals fora del context clínic. Un pas important seria poder disposar de **converses mèdiques reals** en català, o simulades per professionals del sector, sempre amb consentiment informat. Aquestes converses s’haurien de transcriure a mà i s’utilitzarien com a prova independent.

D’altra banda, tot el **soroll de fons** d’hospital ha estat afegit artificialment sobre veu neta i, per tant, les converses reals s’haurien d’enregistrar en diferents unitats, amb el micròfon del portàtil i les distàncies habituals entre metge i pacient. Cal esmentar que les sessions amb pacients sovint es veuen alterades per factors externs: sorolls del propi hospital però també la interrupció d’altres persones que poden entrar, sortir, preguntar, etc. de la sala.

Finalment, s’hauria de realitzar una **validació clínica** dels errors. El WER és una mètrica que tracta tots els errors per igual, però l’impacte a la vida real no és el mateix: equivocar-se d’un article no té la mateixa implicació que fer-ho en una negació, fàrmac o dosi. Es podria analitzar la gravetat dels errors segons una classificació professional.

### 8.2 MILLORES DEL MODEL

La **combinació d’hiperparàmetres** es va trobar amb el model *large-v3* amb dades en català, i es va reutilitzar per a la resta de versions, amb resultats bons. No obstant, una cerca pròpia per a l’anglès i per a cada mida podria millorar els resultats, sobretot per a la LR, que és la que l’article de Whisper [\[3\]](#ref-3) canvia segons la mida de cada model.

Per tal de **reduir l’oblit** d’idiomes, es podria entrenar amb un conjunt mescla de català, castellà i anglès, o bé mantenir els adaptadors separats i carregar-ne un o l’altre segons l’idioma detectat a la conversa. La primera opció encaixa bé en el context de Catalunya, on en una consulta és habitual passar del castellà al català dins una mateixa conversa. La segona opció encaixa bé des de la perspectiva del portàtil, ja que LoRA permet canviar d’un adaptador a un altre sense haver de carregar el model novament.

Per últim, el text del prototip no té **signes de puntuació**, en part perquè les transcripcions del *corpus* estan normalitzades. La idea inicial seria afegir un segon model, lleuger, que restauri la puntuació i les majúscules a partir del text, o bé reentrenar l’adaptador amb transcripcions que conservin la puntuació.

### 8.3 FUNCIONALITATS DEL TRANSCRIPTOR

**Identificar l’interlocutor (diarització)** és un punt que seria interessant treballar. Actualment, el prototip genera un sol bloc de text, sense diferenciar entre metge i pacient. Eines com *pyannote* [\[31\]](#ref-31), [\[32\]](#ref-32) separen l’àudio del parlant i detecten quan dues persones parlen alhora. D’aquesta manera, la transcripció es podria mostrar com un diàleg, més fàcil de llegir i aprofitar.

El prototip permet iniciar, finalitzar i copiar el text. S’han proposat idees d’accions més enllà d’aquestes tres: **pausar,** perquè el professional pugui interrompre la transcripció en els moments que no s’hagin d’enregistrar i després reprendre-la dins la mateixa sessió.

Aconseguir **reduir l’espera** també és un objectiu interessant, ja que el primer text apareix al cap d’uns 16 s.

També s’haurien de realitzar les **proves en altres equips i en sessions més llargues,** per validar els requisits mínims, l’estabilitat del sistema i revisar les targetes òptimes per a executar el sistema.

### 8.4 COM ARRIBAR A L’ÚS CLÍNIC

A partir de la transcripció de la diarització, es podria afegir un model de llenguatge que funcioni en local i que proposi un resum amb l’estructura de la història clínica. Sempre, però, el professional ho hauria de revisar i validar, perquè aquests models poden inventar informació, com hem vist al corrector de l’Experiment 4.

Abans de realitzar cap prova amb pacients, caldria garantir que l’àudio i el text no sortiran de l’equip ni quedaran guardats sense control, i revisar la base reglamentària del RGPD i de l’hospital.

Finalment, voldríem que s’entengués el transcriptor com un sistema integrat a l’hospital i no aïllat, perquè el text arribi directament a la història clínica sense haver-lo de copiar.

## 9. ÚS DE LA INTEL·LIGÈNCIA ARTIFICIAL

En l’elaboració d’aquest projecte hem utilitzat Claude, l’assistent d’intel·ligència artificial d’Anthropic [\[33\]](#ref-33), com a eina de suport. Ho fem constar per transparència i perquè quedi clar en quines tasques ha intervingut.

L’hem fet servir com a suport per:

- L’estructuració de codi, que s’ha realitzat, també, en base a les estructures utilitzades a les diferents pràctiques del curs.

- A nivell de programació, per escriure i depurar el codi en la fase d’entrenament dels models i de creació de la interfície del prototip.

- Per la part de documentació, ens ha ajudat a organitzar tot l’historial de proves i registre de canvis, a redactar informes intermedis i per a resumir la informació a la memòria final, així com corregir-ne la gramàtica.

- Finalment, l’hem utilitzat per fer una revisió del document final, per assegurar-ne la coherència del text, valors, taules i figures.

La IA ha estat una eina més de treball en tot el projecte però en cap cas ha substituït la participació humana. Les decisions del projecte són de l’equip, amb la guia del supervisor: el plantejament dels experiments, la tria de les dades i dels models, l’entrenament, l’avaluació i el desenvolupament del prototip. Els resultats que presentem surten dels nostres experiments i no els ha generat la IA. Hem revisat tot el contingut que ens ha proposat l’eina, hem contrastat les xifres amb els registres originals de les proves i n’hem corregit els errors que hi hem trobat.

Tampoc no hem introduït a l’eina dades personals ni informació de pacients: el projecte treballa amb corpus públics i sintètics, i el prototip funciona en local, sense connexió.

## REFERÈNCIES

<a id="ref-1"></a>\[1\] Consuegra-Fernández, M., Girbal, E., Escarrabill, J., i Sitges, M. (2019). Análisis de la comunicación médico-paciente en el Hospital Clínic: diferencias autoperceptuales entre médicos y pacientes. *XPA & Health Communication*, *3*, 1–13. <https://hdl.handle.net/2445/183954>

<a id="ref-2"></a>\[2\] Toll, E. (2012). The cost of technology. *JAMA*, *307*(23), 2497–2498. <https://doi.org/10.1001/jama.2012.4946>

<a id="ref-3"></a>\[3\] Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., i Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. A *Proceedings of the 40th International Conference on Machine Learning* (Vol. 202, pp. 28492–28518). PMLR. <https://proceedings.mlr.press/v202/radford23a.html>

<a id="ref-4"></a>\[4\] Gassenn, A. E., Andrade, L. G. M., Teodoro, D., i Rodrigues-Jr, J. F. (2025). Medical dialogue audio transcription: Dataset and benchmarking of ASR models. A *Proceedings of the VII Dataset Showcase Workshop (DSW)* (pp. 71–82). Sociedade Brasileira de Computação. <https://doi.org/10.5753/dsw.2025.248010>

<a id="ref-5"></a>\[5\] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., i Chen, W. (2021). *LoRA: Low-rank adaptation of large language models* (arXiv:2106.09685). arXiv. <https://doi.org/10.48550/arXiv.2106.09685>

<a id="ref-6"></a>\[6\] Hugging Face. (s. d.). *PEFT: Exemple int8_training* \[Codi font\]. GitHub. <https://github.com/huggingface/peft/tree/main/examples/int8_training>

<a id="ref-7"></a>\[7\] Gassenn, A. E. (2025). *MedDialog-Audio* \[Conjunt de dades\]. Hugging Face. <https://huggingface.co/datasets/aline-gassenn/MedDialog-Audio>

<a id="ref-8"></a>\[8\] Baevski, A., Zhou, Y., Mohamed, A., i Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. A Advances in Neural Information Processing Systems (Vol. 33, pp. 12449–12460). Curran Associates. <https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html>

<a id="ref-9"></a>\[9\] OpenAI. (2023). *whisper-large-v3* \[Model\]. Hugging Face. <https://huggingface.co/openai/whisper-large-v3>

<a id="ref-10"></a>\[10\] OpenAI. (2024). *whisper-large-v3-turbo* \[Model\]. Hugging Face. <https://huggingface.co/openai/whisper-large-v3-turbo>

<a id="ref-11"></a>\[11\] Language Technologies Unit (Barcelona Supercomputing Center). (2022). aina-translator-en-ca \[Model\]. Hugging Face. <https://huggingface.co/projecte-aina/aina-translator-en-ca>

<a id="ref-12"></a>\[12\] Peiró-Lilja, A., i Giraldo, J. (2026). Grapheme-based Catalan multi-accent text-to-speech (matxa-tts-v2-ca-multiaccent-graphemes) \[Model\]. Hugging Face. <https://huggingface.co/BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes>

<a id="ref-13"></a>\[13\] Ardila, R., Branson, M., Davis, K., Kohler, M., Meyer, J., Henretty, M., Morais, R., Saunders, L., Tyers, F., i Weber, G. (2020). Common Voice: A massively-multilingual speech corpus. A Proceedings of the Twelfth Language Resources and Evaluation Conference (pp. 4218–4222). European Language Resources Association. <https://aclanthology.org/2020.lrec-1.520/>

<a id="ref-14"></a>\[14\] Külebi, B. (2024). ParlamentParla v3: Speech corpus of Catalan parliamentary sessions \[Conjunt de dades\]. Hugging Face. <https://huggingface.co/datasets/projecte-aina/parlament_parla_v3>

<a id="ref-15"></a>\[15\] Hernández Mena, C. D., i Armentano-Oller, C. (2025). The Distilled Catalan YouTube Speech Corpus \[Conjunt de dades\]. Hugging Face. <https://huggingface.co/datasets/BSC-LT/distilled-catalan-youtube-speech>

<a id="ref-16"></a>\[16\] Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C., i Bapna, A. (2023). FLEURS: Few-shot learning evaluation of universal representations of speech. A 2022 IEEE Spoken Language Technology Workshop (SLT) (pp. 798–805). IEEE. <https://doi.org/10.1109/SLT54892.2023.10023141>

<a id="ref-17"></a>\[17\] Wang, C., Riviere, M., Lee, A., Wu, A., Talnikar, C., Haziza, D., Williamson, M., Pino, J., i Dupoux, E. (2021). VoxPopuli: A large-scale multilingual speech corpus for representation learning, semi-supervised learning and interpretation. A Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers) (pp. 993–1003). Association for Computational Linguistics. <https://doi.org/10.18653/v1/2021.acl-long.80>

<a id="ref-18"></a>\[18\] Panayotov, V., Chen, G., Povey, D., i Khudanpur, S. (2015). Librispeech: An ASR corpus based on public domain audio books. A 2015 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) (pp. 5206–5210). IEEE. <https://doi.org/10.1109/ICASSP.2015.7178964>

<a id="ref-19"></a>\[19\] Carletta, J., Ashby, S., Bourban, S., Flynn, M., Guillemot, M., Hain, T., Kadlec, J., Karaiskos, V., Kraaij, W., Kronenthal, M., Lathoud, G., Lincoln, M., Lisowska, A., McCowan, I., Post, W., Reidsma, D., i Wellner, P. (2006). The AMI meeting corpus: A pre-announcement. A S. Renals i S. Bengio (Eds.), Machine learning for multimodal interaction (pp. 28–39). Springer. <https://doi.org/10.1007/11677482_3>

<a id="ref-20"></a>\[20\] Hernández Mena, C. D. (2024). whisper-large-v3-ca-3catparla \[Model\]. Hugging Face. <https://huggingface.co/projecte-aina/whisper-large-v3-ca-3catparla>

<a id="ref-21"></a>\[21\] Hernández Mena, C. D., Armentano Oller, C., Solito, S., i Külebi, B. (2024). 3CatParla: A new open-source corpus of broadcast TV in Catalan for automatic speech recognition. A Proceedings of IberSPEECH 2024 (pp. 176–180). ISCA. <https://doi.org/10.21437/IberSPEECH.2024-36>

<a id="ref-22"></a>\[22\] Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., i Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 29, 3451–3460. <https://doi.org/10.1109/TASLP.2021.3122291>

<a id="ref-23"></a>\[23\] Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., Bossan, B., i Tietz, M. (2022). PEFT: State-of-the-art parameter-efficient fine-tuning methods \[Codi font\]. GitHub. <https://github.com/huggingface/peft>

<a id="ref-24"></a>\[24\] Akiba, T., Sano, S., Yanase, T., Ohta, T., i Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. A Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (pp. 2623–2631). ACM. <https://doi.org/10.1145/3292500.3330701>

<a id="ref-25"></a>\[25\] Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., i Artzi, Y. (2020). BERTScore: Evaluating text generation with BERT. A International Conference on Learning Representations (ICLR 2020). <https://openreview.net/forum?id=SkeHuCVFDr>

<a id="ref-26"></a>\[26\] Gerganov, G. (2022). *whisper.cpp: Port of OpenAI's Whisper model in C/C++* \[Codi font\]. GitHub. <https://github.com/ggml-org/whisper.cpp>

<a id="ref-27"></a>\[27\] Kawrakow, I. (2023). *k-quants* (Pull request \#1684) \[Codi font\]. GitHub. <https://github.com/ggml-org/llama.cpp/pull/1684>

<a id="ref-28"></a>\[28\] Gonzalez-Agirre, A., Pàmies, M., Llop, J., Baucells, I., Da Dalt, S., Tamayo, D., Saiz, J. J., Espuña, F., Prats, J., Aula-Blasco, J., Mina, M., Pikabea, I., Rubio, A., Shvets, A., Sallés, A., Lacunza, I., Palomar, J., Falcão, J., Tormo, L., . . . Villegas, M. (2025). Salamandra technical report (arXiv:2502.08489). arXiv. <https://doi.org/10.48550/arXiv.2502.08489>

<a id="ref-29"></a>\[29\] Hernández Mena, C. D., Messaoudi, A., Solito, S., i España-Bonet, C. (2025). Acoustic model in Language of Spain: whisper-large-v3-LoS \[Model\]. Hugging Face. <https://huggingface.co/BSC-LT/whisper-large-v3-LoS>

<a id="ref-30"></a>\[30\] HiTZ (Basque Center for Language Technology). (2025). whisper-large-v3-es \[Model\]. Hugging Face. <https://huggingface.co/HiTZ/whisper-large-v3-es>

<a id="ref-31"></a>\[31\] Bredin, H. (2023). pyannote.audio 2.1 speaker diarization pipeline: Principle, benchmark, and recipe. A Proceedings of Interspeech 2023 (pp. 1983–1987). ISCA. <https://doi.org/10.21437/Interspeech.2023-105>

<a id="ref-32"></a>\[32\] pyannoteAI. (s. d.). pyannoteAI: Speaker intelligence, diarization, identification, separation. <https://www.pyannote.ai/>

<a id="ref-33"></a>\[33\] Anthropic. (2026). Claude \[Model de llenguatge de gran mida\]. <https://claude.ai>
