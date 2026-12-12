# Historial de desenvolupament — PrototipASR V2

## 2026-11-24 - EXP01: Context de l’encoder

### Modificacions
- Creació d'una DLL experimental independent.
- Canvi de `audio_ctx = 1024` a `audio_ctx = 0`.
- Creació d'un banc de proves comparatiu A/B.

### Resultats
- 6 gravacions i 32 finestres per variant.
- WER A amb deduplicació: 20,55%.
- WER B amb deduplicació: 16,78%.
- Reducció relativa del WER: 18,33%.
- Temps mitjà A: 3,649 s.
- Temps mitjà B: 5,922 s.
- Increment del temps d'inferència: 62,29%.

### Decisions
- Mantenir el model E52 Q5_K.
- Conservar les dues DLL.
- No incorporar encara el context complet al prototip.
- Prioritzar les proves amb finestres mes llargues.
- Mantenir pendent la millora de la deduplicacio.

### Limitacions
- Conjunt experimental reduit.
- 3 gravacions excloses per freqüència diferent de 16 kHz.
- Streaming simulat sobre fitxers gravats.

### Documentació
- documentacio/EXP01_Context_encoder.pdf
- resultats/EXP01/A/
- resultats/EXP01/B/

Estat: FINALITZAT.


## 2026-11-24 - EXP02: Durada de les finestres

### Canvis
- Creat el script EXP02_durada_finestres.py.
- Avaluades finestres de 5, 10, 15, 20 i 25 segons.
- Mantingut el solapament d'1 segon.
- Mantingut el context complet de l'encoder.
- Mantingut el model E52 amb quantització Q5_K.

### Resultats registrats a l'informe (WER amb deduplicació)
- WER W05: 16,78%.
- WER W10: 4,11%.
- WER W15: 5,82%.
- WER W20: 1,03%.
- WER W25: 1,03%.
- Reducció relativa del WER de W05 a W25: 93,88%.
- Reducció del temps total d'inferència de W05 a W25: 75,88%.
- Reducció del nombre d'inferencies: de 32 a 7.
- Sis gravacions analitzades sense errors d'execucio.

### Decisions
- Mantenir el model i la quantització actuals.
- Mantenir el context complet de l'encoder.
- Conservar W10, W20 i W25 com a candidates.
- No seleccionar encara la finestra definitiva.
- Continuar amb EXP03: millora de la deduplicacio.
- Incorporar proves amb gravacions de diversos minuts.

### Limitacions
- Conjunt experimental reduit.
- Audio prèviament enregistrat.
- Una única execució per configuracio.
- Captura real des del micròfon pendent de validar.
- Latència real pendent de mesurar.
- Gestió de buffers, cues i pèrdua de mostres pendent.

### Documentació
- documentacio/EXP02_Durada_finestres.pdf

### Estat
- EXP02 finalitzat.


## 2026-11-24 - EXP03: Deduplicació

### Canvis implementats
- Creació de codi/EXP03 amb còpies dels algorismes originals.
- Creació del mòdul independent metriques_wer.py.
- Càlcul de substitucions, omissions, insercions i WER.
- Validació del mòdul amb 8 proves generiques.
- Creació del comparador EXP03_deduplicacio.py.
- Auditoria individual de les unions entre fragments.
- Protecció contra la sobreescriptura de resultats.
- Parametrització de les carpetes d'entrada i sortida.

### Resultats WER (referència)
| Finestra | Sense deduplicació | Original | V2 |
|---|---:|---:|---:|
| W05 | 27,74% | 16,78% | 11,64% |
| W10 | 11,30% | 4,11% | 4,11% |
| W20 | 4,11% | 1,03% | 1,03% |
| W25 | 2,40% | 1,03% | 1,03% |

### Decisions provisionals
- Mantenir la deduplicació original com a candidata principal.
- Mantenir la V2 com a alternativa.
- Ajornar el desenvolupament de la V3.
- Mantenir el model Q5_K i el context complet de l'encoder.
- Mantenir W10, W20 i W25 com a configuracions candidates.
- Prioritzar les proves de streaming continu i microfon.
- Evitar el sobreajustament als sis àudios de prova.

### Limitacions
- Conjunt experimental reduït a sis gravacions.
- Poques unions entre finestres llargues.
- Absència de validació amb converses continuades.
- Latència real i estabilitat del streaming pendents.
- Cap configuració seleccionada definitivament.

### Documentació
- documentacio/EXP03_Deduplicacio.pdf
- resultats/EXP03/

### Proper pas
- Prova intermèdia de streaming continu abans de l'EXP04.
- Validació amb àudios llargs i captura real pel microfon.
- Avaluació de latència, pèrdua d'informació i estabilitat.


## 2026-11-24 - PS01: Validació inicial del streaming continu

- Nova arquitectura modular amb separació de captura, segmentació, inferència i gestió de cues.
- Segmentador i font de fitxer validats amb 19 proves sintetiques.
- Captura de micròfon validada de manera aillada.
- PS01-A: comparativa W10, W20 i W25 amb un àudio independent de 180 segons.
- RTF: W10 = 0.622, W20 = 0.321, W25 = 0.260.
- PS01-B: prova integrada amb micròfon real de 119.7 segons.
- RTF amb micròfon: 0.329.
- Tots els fragments processats sense errors ni pèrdues internes detectades.
- Processament correcte del fragment parcial final.
- W20 seleccionada com a configuració principal provisional.
- Es mantenen el model E52, la quantització Q5_K i el context complet de l'encoder.
- Detectats problemes de reconeixement i deduplicació entre fragments.
- Pendent de calcular el WER amb una referència literal verificada.
- PS01-C: prova prolongada amb soroll ambiental ajornada.
- Pendent d’incorporar VAD i transcripció progressiva.
- Informe: documentacio/PS01_Streaming_continu.pdf.


## 2026-11-25 - EXP04: Ajornament del VAD

- Confirmat el suport natiu de VAD a whisper.cpp.
- Verificades les funcions VAD exportades a whisper.dll.
- Localitzat un model Silero VAD destinat a proves.
- No s'ha validat la càrrega ni la inferència del model VAD.
- No s'han instal·lat dependències ni modificat el codi.
- S'ajorna EXP04 per prioritzar la transcripció progressiva i la integració final.
- Es manté el filtre RMS actual.
- Es manté E52 + LoRA Q5_K com a únic model neuronal del prototip.


## 2026-11-25 - EXP05: Transcripcio progressiva

- Implementat un segmentador progressiu P10/W20 amb solapament d'1 s.
- Separació del text provisional i consolidat.
- Prioritzacio dels fragments consolidats en cas de sobrecarrega.
- Reutilització del model Q5_K, context complet de l'encoder, filtre RMS i deduplicació original.
- Validacions sintètiques: 16/16 proves superades.
- Prova amb fitxer de 180 s: RTF 0.665, primer text en 16.32 s sense càrrega i actualitzacions cada 9.44 s de mitjana.
- Prova amb micròfon de 119.7 s: RTF 0.606, primer text en 16.27 s sense càrrega i actualitzacions cada 9.55 s de mitjana.
- Tots els fragments processats, sense pèrdues internes de mostres ni incidències registrades.
- Es manté P10/W20 com a configuració candidata per al prototip V2.
- Valoració inicial favorable de l'usuari, pendent de validar amb la interfície gràfica.
- Millora de la precisió (WER) no demostrada.
- Pendents: consum de CPU i RAM, converses llargues i soroll hospitalari.
- Informe: documentacio/EXP05_Transcripcio_progressiva.pdf.
- EXP05 finalitzat.


## 2026-11-25 - EXP06: Captura, buffers i rendiment

Estat: FINALITZAT

### Implementacions
- Bridge EXP06 amb nombre de fils ASR configurable.
- Assignació automàtica del 75% dels processadors lògics accessibles.
- Possibilitat de configurar manualment el nombre de fils.
- Monitoratge de CPU i RAM amb psutil.
- Comprovació dels requisits de l'equip abans de carregar el model.
- Avís i confirmació de l'usuari si no es compleixen els minims.
- Bloqueig només davant incompatibilitats tècniques detectades.
- Aturada manual ordenada de la captura mitjançant ENTER.
- Conservació i processament dels fragments pendents.

### Requisits de rendiment estimats

Llindars orientatius, pendents de validació en altres equips.
- Mínims: 8 processadors lògics accessibles, 7 GiB de RAM
  utilitzable i 2 GiB de RAM disponible.
- Recomanats: 12 processadors lògics accessibles, 14 GiB de RAM
  utilitzable i 4 GiB de RAM disponible.
- Plataforma del portable: Windows de 64 bits.

### Resultats principals
- Configuracio: P10/W20, solapament 1 s, Q5_K i 9 fils ASR.
- Prova de 180 s: 100% de les mostres rebudes processades
  pel segmentador, sense errors ni incidències registrades.
- RTF global d'inferència: 0.691.
- CPU total mitjana: 53.55%.
- CPU total màxima registrada: 93.3%.
- RAM màxima del proces: 788.72 MiB.
- Validacions de compatibilitat i autorització: 3/3.
- Aturada manual: 108.6 s de captura, 12/12 fragments
  processats, sense errors ni text provisional pendent.

### Decisions
- Mantenir el model E52 quantitzat Q5_K.
- Mantenir la transcripció progressiva P10/W20.
- No limitar tots els equips a un nombre fix de fils.
- Permetre l'execució per sota dels requisits de rendiment
  amb autorització explícita de l'usuari.
- Reutilitzar els motors PS01 i EXP05 sense modificar-los.

### Limitacions i proves pendents
- Estabilitat en sessions de llarga durada.
- Aturada manual durant una inferència activa.
- Rendiment real en altres equips.
- Validació dels requisits mínims en maquinari real.
- Ajust dinàmic dels fils durant l'execució no implementat.

### Documentació
- documentacio/EXP06_Captura_buffers_rendiment.pdf

### Següent fase
- EXP07: integració del prototip amb interfície gràfica.


## 2026-11-25 - EXP07: Interfície gràfica

Estat: FINALITZAT

### Implementació

- Creació de la carpeta codi/EXP07.
- Creació d'estil_gui.py amb el disseny corporatiu.
- Creació de prototip_asr_v2.py amb Tkinter.
- Creació de controlador_sessio.py.
- Integració dels motors validats a PS01, EXP05 i EXP06.
- Separació del fil gràfic i el processament ASR.
- Comunicació mitjançant cues d'esdeveniments.
- Transcripció progressiva P10/W20.
- Text provisional en gris i cursiva.
- Text consolidat en negre.
- Aturada ordenada i processament dels fragments pendents.
- Comptador de temps de captura.
- Monitoratge global de CPU i RAM cada segon.
- Visualització dels fils ASR assignats.
- Comprovació de compatibilitat a l'inici i abans de cada sessió.
- Confirmació explícita si no es compleixen els mínims.
- Funcions Copiar text i Desar text en TXT UTF-8.
- Confirmació abans de substituir una transcripció anterior.
- Sense desament automàtic de transcripcions.

### Configuració mantinguda

- Model Whisper E52 quantitzat Q5_K.
- Context complet de l'encoder.
- Finestra provisional: 10 segons.
- Finestra consolidada: 20 segons.
- Solapament: 1 segon.
- Llindar RMS: 0,008.
- Assignació automàtica del 75% dels fils accessibles.
- Deduplicació exacta.
- Processament local mitjançant CPU.

### Resultats del controlador

- Durada de captura: 25,1 segons.
- Durada total: 33,76 segons.
- Blocs rebuts: 251.
- Mostres capturades: 401.600.
- Mostres segmentades: 401.600.
- Provisionals processats: 1 de 1.
- Consolidats processats: 2 de 2.
- Primer text: 17,71 segons.
- Màxim de blocs en cua: 1.
- Màxim de fragments en cua: 1.
- Errors: 0.
- Incidències: 0.
- Text provisional final: buit.

### Validació gràfica

- Transcripció real des del micròfon.
- Visualització i correcció del text provisional.
- Millora percebuda de l'experiència d'usuari.
- Monitoratge de CPU i RAM operatiu.
- Assignació de 9 fils ASR dels 12 accessibles.
- Equip de prova classificat com a compatible.
- Funcions Copiar i Desar validades.
- Sessions consecutives validades.
- Aturada immediata validada.
- Sessió en silenci validada.
- Tancament durant la captura validat.

Les proves funcionals finals es registren segons
la confirmació de l'usuari, sense registres
instrumentals detallats per a cada cas.

### Limitacions i treball pendent

- Reduir la latència de la primera transcripció.
- Millorar la precisió i la puntuació.
- Validar sessions de llarga durada.
- Validar el funcionament en altres equips.
- Validar els requisits mínims de rendiment.
- Adaptar les rutes per a la distribució portable.
- Generar i validar l'executable independent de Python.
- No s'ha calculat el WER en aquest experiment.

### Documentació

- documentacio/EXP07_Interficie_grafica.pdf

### Següent fase

EXP08: Generació i validació del PrototipASR V2 portable.


## 2026-11-25 - EXP08: Versió portable V2

Estat: FINALITZAT

### Implementació
- Adaptació de les rutes per al mode portable.
- Creació de còpies independents del motor ASR,
  controlador de sessió i aplicacio grafica.
- Configuracio reproduïble de PyInstaller mitjançant
  el fitxer config/PrototipASR_V2.spec.
- Compilació en mode onedir, sense consola ni UPX.
- Exclusió de biblioteques d'entrenament innecessaries.
- Reutilització del model E52 Q5_K i del bridge EXP06.
- Conservació dels fitxers i experiments originals.

### Resultats
- Compilació completada correctament.
- Executable V2: 4,68 MiB.
- Model quantitzat: 547,45 MiB.
- ZIP V2: 560,21 MiB.
- ZIP V1: 558,95 MiB.
- Increment de mida: 1,26 MiB (+0,23%).

### Validacions
- Càrrega del model en mode desenvolupament.
- Simulació de les rutes en mode portable.
- Execució correcta de l'aplicacio compilada.
- Validació funcional amb el microfon.
- Execució correcta fora del repositori original.
- Generació del ZIP de distribucio.

### Limitacions i validacions pendents
- Proves en altres ordinadors sense entorn Python.
- Validació del ZIP extret en un altre equip.
- Validació amb maquinari de requisits minims.
- Sessions de transcripció de llarga durada.
- Avaluació quantitativa amb converses reals amb soroll.

### Productes generats durant la compilació (no inclosos al codi font)
- dist/PrototipASR_V2/
- dist/PrototipASR_V2_Portable.zip

### Fitxers de configuració i documentació
- config/PrototipASR_V2.spec
- documentacio/EXP08_Versio_portable.pdf


## 2026-12-11 - Preparació de l’entrega de codi font i experiments

- Conservació de l’estructura original dels experiments i de les dependències relatives.
- Exclusió dels tres scripts auxiliars redundants d’EXP03, dels fitxers temporals i dels ZIP de resultats duplicats.
- Incorporació del model quantitzat, els tres bridges amb codi font i DLL, i les quatre biblioteques natives necessàries.
- Conservació de les mostres experimentals i dels resultats originals, amb les excepcions de privacitat indicades a continuació.
- Eliminació de les transcripcions personals TXT i dels camps de text transcrit dels CSV i JSON de les tres proves amb micròfon.
- Substitució de cinc rutes absolutes d’àudio per rutes relatives a PrototipASR_V2.
- Fixació de les versions de les dependències Python i conservació del fitxer de configuració de PyInstaller.
- Revisió estàtica de les importacions i de la sintaxi: 30/30 fitxers correctes (29 Python i un SPEC).
- Incorporació de les llicències MIT de Whisper, Whisper.cpp i GGML.

### Limitacions de l’entrega

- No s’ha recompilat ni executat el prototip des de l’estructura d’entrega.
- Les biblioteques natives es distribueixen precompilades; no s’inclou tot el repositori de Whisper.cpp.
- Les condicions de redistribució de les mostres externes i els avisos addicionals de tercers estan pendents de verificació.
- La revisió de privacitat dels resultats textuals no equival a una auditoria completa de tota la documentació.
