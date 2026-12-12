# PrototipASR V2

Projecte final del Postgrau en Intel·ligència Artificial — Universitat Politècnica de Catalunya (UPC).

## 1. Context i objectiu

El projecte estudia l'adaptació de models de reconeixement automàtic de la parla (ASR) en català a entorns hospitalaris amb soroll de fons. El prototip V2 trasllada el model E52, derivat de Whisper large-v3-turbo i adaptat mitjançant LoRA, a una aplicació de transcripció contínua en CPU.

Aquesta entrega acompanya l'apartat 4.2.10 de la memòria i conserva el codi, els recursos, els informes i els resultats dels experiments que fonamenten les decisions del prototip. És un prototip de recerca, no un producte clínic validat.

## 2. Funcionament

L'aplicació captura àudio del micròfon, el segmenta i genera transcripcions progressives. El text provisional apareix en gris i cursiva; el text consolidat, en negre. La interfície permet iniciar i aturar sessions, consultar el consum global de CPU i RAM, copiar el text i desar-lo en TXT UTF-8.

```text
Micròfon o fitxer (proves)
    -> Captura i cua de blocs
    -> Segmentació progressiva P10/W20
    -> Cua de fragments (prioritat als consolidats)
    -> Inferència Whisper.cpp / E52 Q5_K
    -> Deduplicació i consolidació
    -> Interfície gràfica o resultats experimentals
```

La captura, la segmentació i la inferència estan separades. En cas de sobrecàrrega es poden ometre provisionals obsolets; els consolidats pendents es prioritzen. L'aturada ordenada permet processar els fragments pendents i el fragment parcial final. El model es carrega una vegada per sessió.

## 3. Configuració final

| Paràmetre | Valor |
|---|---|
| Model | E52, Whisper large-v3-turbo adaptat amb LoRA |
| Quantització | Q5_K |
| Inferència | CPU, Whisper.cpp, greedy, català |
| Context de l'encoder | Complet (`audio_ctx = 0`) |
| Àudio | Mono, 16 kHz, float32 durant el processament |
| Bloc de captura | 1.600 mostres (100 ms) |
| Finestra provisional | 10 s |
| Finestra consolidada | 20 s |
| Solapament | 1 s |
| Filtre de silenci | RMS 0,008 |
| Deduplicació | Coincidència exacta de paraules normalitzades |
| Fils ASR | 75% dels processadors lògics accessibles, arrodonit a la baixa, mínim 1 |
| Interfície | Tkinter |
| Distribució | Windows x64, PyInstaller onedir |

No s'utilitza un model VAD addicional ni es fa diarització. L'assignació de fils no s'ajusta dinàmicament durant la sessió.

## 4. Experiments

| Bloc | Objectiu i decisió |
|---|---|
| EXP01 | Comparar el context reduït i complet de l'encoder. Conservar el context complet com a candidat. |
| EXP02 | Comparar finestres de 5, 10, 15, 20 i 25 s amb solapament d'1 s. |
| EXP03 | Comparar absència de deduplicació, deduplicació exacta i aproximada. Seleccionar l'exacta per a la configuració final. |
| PS01 | Validar la captura, la segmentació i el streaming continu. Seleccionar W20 provisionalment. |
| EXP04 | Estudiar la viabilitat del VAD; implementació ajornada. |
| EXP05 | Implementar la transcripció progressiva P10/W20. |
| EXP06 | Configurar els fils ASR, monitorar recursos i gestionar requisits i aturada. |
| EXP07 | Integrar els motors en una interfície gràfica. |
| EXP08 | Adaptar les rutes i generar la distribució portable. |

El CHANGELOG conserva la cronologia i els informes PDF de `documentacio/` descriuen els experiments amb més detall. EXP04 no té un motor VAD implementat ni resultats d'inferència VAD.

## 5. Estructura de l'entrega

El README es troba dins de `PrototipASR_V2/`. L'arrel de treball és la carpeta superior que conté també el model i les dependències compartides.

```text
Entrega_PrototipASR_V2/
├── PrototipASR_V2/
│   ├── codi/
│   │   ├── EXP03/    # Deduplicació i mètriques WER
│   │   ├── PS01/     # Captura, segmentació i motor continu
│   │   ├── EXP05/    # Motor i segmentador progressius
│   │   ├── EXP06/    # Motor configurable, recursos i requisits
│   │   ├── EXP07/    # Interfície i controlador de sessió
│   │   └── EXP08/    # Adaptació portable i punt d'entrada final
│   ├── bridge/      # Bridges EXP01 i EXP06 (CPP i DLL)
│   ├── config/      # PrototipASR_V2.spec
│   ├── proves/      # Scripts experimentals i audios_PS01/
│   ├── resultats/   # Resultats experimentals conservats
│   ├── documentacio/ # Informes PDF i esquemes SVG
│   ├── CHANGELOG.md
│   └── README.md
├── codi/whisper_bridge/ # Bridge original (CPP i DLL)
├── model_ggml_e52/      # ggml-model-q5_k.bin
├── mostres/             # Mostres i CSV de referències
├── whisper.cpp/build/bin/Release/ # Quatre DLL natives
├── llicencies/
├── requirements.txt
└── requirements-build.txt
```

Les rutes relatives originals permeten compartir un únic model entre els experiments. No s'inclouen entorns virtuals, checkpoints d'entrenament, fitxers temporals, executables antics ni ZIP redundants. Les carpetes de compilació i distribució del prototip es generen durant l'empaquetament.

## 6. Requisits

| Recurs | Mínim estimat | Recomanat |
|---|---:|---:|
| Processadors lògics accessibles | 8 | 12 |
| RAM utilitzable | 7 GiB | 14 GiB |
| RAM disponible | 2 GiB | 4 GiB |

Plataforma: Windows de 64 bits. Per a la captura real cal un micròfon compatible amb la configuració d'àudio. Per al desenvolupament i la compilació es recomana Python 3.11.9 x64 amb Tkinter i PowerShell.

Els llindars de rendiment són estimacions, no mínims demostrats en diversos equips. L'aplicació avisa si no es compleixen i demana confirmació explícita per continuar per sota dels mínims. Les incompatibilitats tècniques detectades impedeixen iniciar la sessió.

## 7. Execució en desenvolupament

Des de l'arrel `Entrega_PrototipASR_V2`, en PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe PrototipASR_V2\codi\EXP08\prototip_asr_v2_portable.py
```

Les versions principals de les dependències estan fixades; no es tracta d'un bloqueig complet de totes les dependències transitives. No cal instal·lar PyTorch ni Transformers per executar el prototip.

## 8. Generació de la distribució portable

Des de la mateixa arrel, amb l'entorn virtual creat:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe -m PyInstaller --clean --distpath PrototipASR_V2\dist --workpath PrototipASR_V2\build\pyinstaller PrototipASR_V2\config\PrototipASR_V2.spec
```

Copieu el model, el bridge EXP06 i les quatre DLL natives al costat de l'executable generat:

```powershell
$desti = 'PrototipASR_V2\dist\PrototipASR_V2'
Copy-Item model_ggml_e52\ggml-model-q5_k.bin $desti -ErrorAction Stop
Copy-Item PrototipASR_V2\bridge\whisper_bridge_exp06.dll $desti -ErrorAction Stop
foreach ($dll in @('whisper.dll','ggml.dll','ggml-base.dll','ggml-cpu.dll')) {
    Copy-Item "whisper.cpp\build\bin\Release\$dll" $desti -ErrorAction Stop
}
```

La distribució resultant conté l'executable, `_internal/` i els sis recursos externs. No requereix una instal·lació independent de Python. Les DLL natives es proporcionen precompilades: no s'inclou el repositori complet ni l'entorn necessari per reconstruir Whisper.cpp des de zero.

## 9. Resultats principals

| Experiment | Resultat registrat |
|---|---|
| EXP01 | WER amb deduplicació: 20,55% (context reduït) i 16,78% (complet). |
| EXP02/03 | WER amb deduplicació exacta: 1,03% amb W20 i W25. |
| PS01 | RTF d'inferència W20: 0,321 en fitxer de 180 s; 0,329 en micròfon. |
| EXP05 | RTF 0,665 en fitxer de 180 s; primer text en 16,32 s sense càrrega del model; actualitzacions cada 9,44 s de mitjana. |
| EXP06 | Amb 9 fils ASR: RTF 0,691; CPU global mitjana 53,55%; RAM màxima del procés 788,72 MiB. |
| EXP08 | ZIP portable generat de 560,21 MiB. |

El RTF d'inferència és la suma dels temps d'inferència dividida per la durada de l'àudio; no equival a la latència percebuda. Els WER d'EXP01–EXP03 provenen de sis gravacions (aproximadament 123 s i 292 paraules de referència). No es poden extrapolar directament a converses hospitalàries reals.

## 10. Dades, privacitat i reproducció

Les mostres inicials procedeixen de MedDialog-CA i del Parlament. Tres mostres del Parlament es van excloure per no tenir la freqüència de mostreig requerida. El CSV conserva els camps `referencia` i `esperat`, inclosos els ajustos originals. PS01 i els experiments posteriors utilitzen també una conversa simulada de 180 s i proves amb micròfon.

Les transcripcions personals de les tres proves amb micròfon s'han retirat dels TXT, CSV i JSON distribuïts; es conserven les mètriques. Cinc configuracions de fitxer utilitzen rutes d'àudio relatives a `PrototipASR_V2/`. L'aplicació gràfica processa l'àudio localment i no desa automàticament les transcripcions; l'exportació és voluntària. Els scripts experimentals sí que poden generar registres textuals.

Per repetir experiments, utilitzeu una còpia de treball separada i preserveu els resultats entregats. EXP01 i EXP02 impedeixen executar-se sobre carpetes de sortida no buides. No s'ha de modificar la referència experimental per millorar artificialment el WER.

## 11. Validació i limitacions

La compilació original i les proves funcionals es documenten als informes experimentals. En preparar aquesta entrega s'han revisat les importacions i la sintaxi de 29 scripts Python i un fitxer SPEC, sense errors de sintaxi. No s'ha repetit la compilació ni l'execució des de l'estructura d'entrega.

Queden pendents l'avaluació quantitativa amb converses hospitalàries reals, la validació de sessions llargues, les proves en altres equips i la comprovació dels llindars mínims de rendiment. La transcripció progressiva redueix l'espera inicial, però no s'ha demostrat que millori el WER. Poden persistir errors de reconeixement i unions imperfectes entre fragments. Cal supervisió humana abans de qualsevol ús assistencial.

## 12. Llicències i documentació

La carpeta `llicencies/` conté els textos MIT de Whisper, Whisper.cpp i GGML i el document `PROCEDENCIA.md`. Les condicions de redistribució de les dades externes i els avisos addicionals de tercers estan pendents de verificació. No s'ha completat una auditoria de privacitat de tota la documentació gràfica.

Consulteu `CHANGELOG.md` per a l'evolució tècnica i `documentacio/` per als informes experimentals.
