# PrototipASR V2 — Guia de compilació i distribució

Projecte final del Postgrau en Intel·ligència Artificial (UPC).

## 1. Abast

Aquesta guia descriu la generació de l'aplicació portable per a Windows x64 a partir del codi font i els recursos disponibles al repositori GitHub i a la Release `PrototipASR_V2`.

No cal repetir l'entrenament, la quantització ni els experiments. El model E52 Q5_K i les biblioteques natives són dependències d'entrada precompilades. La compilació de l'aplicació Python es fa amb PyInstaller en mode `onedir`, sense consola ni UPX.

La compilació original es documenta a EXP08. Les instruccions següents s'han adaptat a l'estructura de distribució del repositori, però no s'han tornat a executar en Windows.

## 2. Preparació

Cal Windows de 64 bits, PowerShell, Python 3.11.9 x64 (versió de referència) amb Tkinter, accés als paquets Python i espai suficient per a l'entorn virtual, els fitxers intermedis i la distribució. Es recomana disposar de diversos GiB lliures. Per a la prova funcional cal un micròfon. Consulteu el [README tècnic](PrototipASR_V2/README.md) per als requisits de rendiment estimats.

### 2.1. Descàrrega del codi font

Accediu a la [Release PrototipASR_V2](https://github.com/u1050411/asr-noisy-hospital/releases/tag/PrototipASR_V2) del repositori i descarregueu el fitxer **Source code (zip)**.

Descomprimiu-lo en una carpeta nova i accediu a la carpeta `prototip`, que conté el codi font, els recursos natius, la configuració i la documentació del prototip.

### 2.2. Descàrrega del model

Descarregueu el fitxer [ggml-model-q5_k.bin](https://github.com/u1050411/asr-noisy-hospital/releases/download/PrototipASR_V2/ggml-model-q5_k.bin) disponible a la mateixa Release.

Creeu la carpeta `model_ggml_e52` dins de `prototip` i copieu-hi el model descarregat, mantenint el nom original del fitxer.

L'estructura de treball ha de ser la següent:

```text
prototip/
├── PrototipASR_V2/
│   ├── bridge/
│   ├── codi/
│   ├── config/
│   ├── documentacio/
│   ├── proves/
│   ├── resultats/
│   ├── CHANGELOG.md
│   └── README.md
├── codi/
│   └── whisper_bridge/
├── llicencies/
├── model_ggml_e52/
│   └── ggml-model-q5_k.bin
├── mostres/
├── whisper.cpp/
│   └── build/bin/Release/
├── COMPILACIO.md
├── README.md
├── VALIDACIO.md
├── requirements.txt
└── requirements-build.txt
```

No cal descarregar l'aplicació portable per generar-la des del codi font.

### 2.3. Preparació de l'entorn Python

Obriu PowerShell dins de la carpeta `prototip`, que conté `requirements.txt` i les carpetes `PrototipASR_V2`, `model_ggml_e52` i `whisper.cpp`.

Totes les comandes següents parteixen d'aquesta carpeta. No cal activar l'entorn virtual.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m tkinter
```

Tanqueu la finestra de prova de Tkinter abans de continuar. Si una comanda falla, resoleu l'error abans de passar al pas següent. Les versions principals fixades són numpy 1.26.4, sounddevice 0.5.6, soundfile 0.14.0, psutil 7.2.2, cffi 2.1.1, PyInstaller 6.22.3 i pyinstaller-hooks-contrib 2026.10. No constitueixen un bloqueig complet de dependències transitives.

## 3. Comprovació dels recursos

```powershell
$recursos = @(
    'model_ggml_e52\ggml-model-q5_k.bin',
    'PrototipASR_V2\bridge\whisper_bridge_exp06.dll',
    'whisper.cpp\build\bin\Release\whisper.dll',
    'whisper.cpp\build\bin\Release\ggml.dll',
    'whisper.cpp\build\bin\Release\ggml-base.dll',
    'whisper.cpp\build\bin\Release\ggml-cpu.dll'
)
foreach ($f in $recursos) {
    if (-not (Test-Path -LiteralPath $f -PathType Leaf)) {
        throw "Falta el recurs: $f"
    }
}
Get-Item -LiteralPath $recursos | Select-Object Name, Length
```

El model ocupa aproximadament 547,45 MiB. El bridge EXP06 utilitza sis arguments en la funció de transcripció, inclòs el nombre de fils ASR. No s'ha de substituir pel bridge EXP01 ni pel de la versió inicial. Manteniu el conjunt de DLL natives compatibles entre si.

## 4. Prova en desenvolupament

```powershell
.\.venv\Scripts\python.exe .\PrototipASR_V2\codi\EXP08\prototip_asr_v2_portable.py
```

Comproveu l'obertura de la interfície, l'inici d'una sessió amb micròfon, l'aparició del text provisional i consolidat, l'aturada ordenada i l'exportació voluntària del text. Tanqueu l'aplicació abans de compilar. Aquesta prova és una instrucció de validació, no un resultat obtingut sobre l'entrega.

## 5. Compilació

El fitxer `PrototipASR_V2/config/PrototipASR_V2.spec` defineix el punt d'entrada EXP08, les rutes dels mòduls, la recollida de recursos de sounddevice i soundfile i l'exclusió de biblioteques d'entrenament innecessàries. No cal modificar-lo.

```powershell
if (Test-Path '.\PrototipASR_V2\dist\PrototipASR_V2') {
    throw 'La carpeta de distribucio ja existeix. Utilitzeu una copia de treball nova.'
}
.\.venv\Scripts\python.exe -m PyInstaller --clean `
    --distpath '.\PrototipASR_V2\dist' `
    --workpath '.\PrototipASR_V2\build\pyinstaller' `
    '.\PrototipASR_V2\config\PrototipASR_V2.spec'
if ($LASTEXITCODE -ne 0) { throw 'Error de compilacio' }
```

## 6. Incorporació dels recursos externs

En la mateixa sessió de PowerShell, amb la variable `$recursos` definida al pas 3:

```powershell
$desti = '.\PrototipASR_V2\dist\PrototipASR_V2'
if (-not (Test-Path "$desti\PrototipASR_V2.exe" -PathType Leaf)) {
    throw 'No sha generat lexecutable'
}
foreach ($f in $recursos) {
    Copy-Item -LiteralPath $f -Destination $desti -ErrorAction Stop
}
Copy-Item '.\llicencies' -Destination $desti -Recurse -ErrorAction Stop
Get-ChildItem $desti
```

Estructura resultant:

```text
PrototipASR_V2/
├── PrototipASR_V2.exe
├── _internal/
├── ggml-model-q5_k.bin
├── whisper_bridge_exp06.dll
├── whisper.dll
├── ggml.dll
├── ggml-base.dll
├── ggml-cpu.dll
└── llicencies/
```

La carpeta de llicències és una incorporació explícita a la distribució descrita en aquesta guia. Cal completar els avisos de tercers aplicables abans de redistribuir-la. No s'han d'incloure les mostres experimentals, els resultats ni l'entorn virtual en el portable.

## 7. Validació i generació del ZIP

```powershell
& '.\PrototipASR_V2\dist\PrototipASR_V2\PrototipASR_V2.exe'
```

Repetiu les comprovacions funcionals del pas 4. Tanqueu l'aplicació. Genereu el ZIP sense sobreescriure una distribució existent:

```powershell
$zip = '.\PrototipASR_V2\dist\PrototipASR_V2_Portable.zip'
if (Test-Path $zip) { throw 'El ZIP ja existeix' }
Compress-Archive -LiteralPath '.\PrototipASR_V2\dist\PrototipASR_V2' `
    -DestinationPath $zip -CompressionLevel Optimal -ErrorAction Stop
Get-Item $zip | Select-Object Name, Length
```

Extraieu el ZIP en una carpeta nova i executeu l'aplicació extreta. Verifiqueu també que `_internal` i els recursos s'han inclòs íntegrament. Idealment, repetiu la prova en un Windows x64 sense Python instal·lat. El ZIP original d'EXP08 ocupava 560,21 MiB; aquesta mida és orientativa, no un criteri d'identitat binària.

L'aplicació portable final del projecte està disponible a la [Release PrototipASR_V2](https://github.com/u1050411/asr-noisy-hospital/releases/tag/PrototipASR_V2).

## 8. Límits de la reconstrucció

El codi C++ dels bridges es conserva com a documentació tècnica i font de les adaptacions. La reconstrucció de les DLL natives requeriria el repositori complet de Whisper.cpp, les capçaleres i biblioteques d'enllaç compatibles, les revisions exactes i l'entorn de compilació C++ corresponent. Aquests elements no formen part d'aquesta entrega. La carpeta `whisper.cpp` només conté les DLL necessàries en les rutes originals.

La guia permet reconstruir l'empaquetament de l'aplicació a partir dels recursos proporcionats, no reproduir bit a bit les DLL o el model entrenat. No s'ha verificat una nova compilació sobre aquesta estructura ni s'ha completat l'auditoria de llicències de tercers.

Consulteu el [README tècnic](PrototipASR_V2/README.md), el [CHANGELOG](PrototipASR_V2/CHANGELOG.md) i els [informes experimentals](PrototipASR_V2/documentacio/) per a l'abast de les validacions efectuades.
