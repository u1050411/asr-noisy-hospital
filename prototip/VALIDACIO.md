# PrototipASR V2 — Validació i protocol de comprovació

Projecte final del Postgrau en Intel·ligència Artificial (UPC).

## 1. Abast

Aquest document diferencia les proves efectuades durant el desenvolupament, les comprovacions estàtiques de l'entrega i les proves que cal executar després d'una nova compilació. No constitueix una certificació clínica ni una garantia de rendiment en qualsevol equip.

## 2. Evidència experimental disponible

Els informes es troben a `PrototipASR_V2/documentacio/` i els registres conservats a `PrototipASR_V2/resultats/`. El CHANGELOG descriu la cronologia i les decisions.

| Fase | Evidència registrada | Abast |
|---|---|---|
| EXP01–EXP03 | Comparatives de context, finestres i deduplicació | Sis gravacions; no representen tota la variabilitat hospitalària. |
| PS01 | 19 proves sintètiques de segmentació i font d'àudio; proves de fitxer i micròfon | Conservació interna de mostres i processament del fragment final. |
| EXP04 | Revisió del suport VAD | Integració ajornada; no s'ha validat cap model VAD. |
| EXP05 | 16/16 proves sintètiques superades; streaming progressiu amb fitxer i micròfon | Millora del temps fins al primer text; millora del WER no demostrada. |
| EXP06 | Monitoratge de recursos, comprovació de requisits i aturada manual | Tres comprovacions simulades de compatibilitat; llindars de rendiment estimats. |
| EXP07 | Prova instrumental del controlador i comprovacions funcionals de la GUI | Les comprovacions funcionals finals no disposen de registres instrumentals detallats per a cada cas. |
| EXP08 | Compilació original, execució amb micròfon i trasllat fora del repositori | No equival a una reconstrucció verificada des de l'entrega actual. |

## 3. Comprovacions efectuades durant la preparació de l'entrega

| Comprovació | Resultat |
|---|---|
| Estructura i dependències relatives | Conservades les rutes originals necessàries per als scripts seleccionats. |
| Sintaxi Python i SPEC | 30/30 fitxers analitzats correctament: 29 Python i un SPEC. |
| Importacions | Revisades estàticament; dependències principals identificades als fitxers requirements. |
| Recursos natius i model | Copiats els tres bridges amb font i DLL, les quatre DLL natives i el model E52 Q5_K. |
| Resultats duplicats | Exclosos quatre ZIP redundants després de comparar noms i longituds de les entrades amb els fitxers conservats. No s'ha verificat identitat binària. |
| Privacitat dels resultats | Retirats tres TXT de micròfon i els camps de transcripció dels sis CSV/JSON corresponents; absència d'aquests camps comprovada. |
| Rutes personals | Substituïdes cinc rutes absolutes d'àudio en JSON per rutes relatives a PrototipASR_V2; cerca posterior sense coincidències amb els patrons de rutes personals revisats. |
| Llicències | Incorporats els tres textos MIT principals; drets de redistribució de mostres i avisos addicionals pendents. |

Les modificacions de CSV i JSON poden alterar-ne el format de serialització. No s'ha fet una comparació exhaustiva de tots els valors numèrics abans i després. No s'ha fet una auditoria completa de privacitat dels PDF i altres elements gràfics. L'anàlisi de sintaxi no comprova la càrrega de DLL, la resolució efectiva d'importacions ni el comportament en execució.

## 4. Protocol de validació després d'una nova compilació

Executeu les proves en una còpia de treball independent, seguint `COMPILACIO.md`. Utilitzeu àudio fictici o no sensible. Registreu la versió de Windows, Python (si escau), CPU, processadors accessibles, RAM total i disponible, dispositiu d'àudio, data i incidències. Les proves següents estan proposades, no executades sobre l'entrega actual.

| ID | Prova | Criteri d'acceptació |
|---|---|---|
| VF01 | Instal·lació de dependències i Tkinter | pip check sense conflictes i finestra Tkinter operativa. |
| VF02 | Execució en desenvolupament | La GUI s'obre sense errors. |
| VF03 | Comprovació de recursos i compilació | Recursos presents; PyInstaller finalitza correctament. |
| VF04 | Execució del portable | La GUI s'obre i permet carregar el model en iniciar una sessió. |
| VF05 | Captura amb micròfon | La parla produeix text i no es registren errors de captura. |
| VF06 | Transcripció progressiva | El text provisional gris i en cursiva és substituït pel consolidat negre. |
| VF07 | Aturada ordenada | Es finalitzen els fragments pendents; no queda text provisional. |
| VF08 | Aturada durant inferència | L'aplicació continua responent i finalitza sense abandonar fragments consolidats pendents. |
| VF09 | Aturada immediata i silenci | Finalització sense bloqueig ni errors; el silenci per sota del llindar RMS no genera text. |
| VF10 | Sessions consecutives | Es pot iniciar una nova sessió després de finalitzar l'anterior; es demana confirmació abans de substituir text existent. |
| VF11 | Tancament durant captura | Es demana confirmació i es completa l'aturada abans de tancar. |
| VF12 | Monitoratge | CPU i RAM s'actualitzen; el nombre de fils assignats és coherent amb els processadors accessibles. |
| VF13 | Requisits | Avisos i confirmació quan no es compleixen els mínims; bloqueig davant incompatibilitats tècniques detectades. |
| VF14 | Exportació i privacitat | Copiar i desar recuperen el text consolidat; TXT UTF-8 llegible; sense desament automàtic de transcripcions. |
| VF15 | Portabilitat | El ZIP extret funciona en una carpeta independent i, preferentment, en un altre Windows x64 sense Python. |
| VF16 | Sessió prolongada | Sessió de prova d'almenys 10 minuts sense bloquejos; registre de recursos, cues i incidències. |
| VF17 | Rendiment i precisió | Mesurar RTF, latència, cues, CPU, RAM i WER amb referències literals verificades; informar de les condicions i dels errors. |

Per a VF08, VF16 i VF17, utilitzeu també els scripts instrumentats quan sigui necessari: la GUI no exposa totes les mètriques internes. No es pressuposa que totes les proves superin els criteris. Si una prova no és aplicable o no es pot executar, registreu-ne el motiu.

## 5. Interpretació de les mètriques

- RTF d'inferència: suma dels temps d'inferència dividida per la durada de l'àudio. Un valor inferior a 1 indica capacitat de processament superior a la durada de l'àudio en aquella prova, però no garanteix latència baixa ni estabilitat prolongada.
- Latència: distingir el temps fins al primer text, el retard després de rebre un fragment i els intervals entre actualitzacions.
- Conservació de mostres: comparar mostres rebudes i segmentades, incidències i fragments processats. Aquesta comprovació interna no demostra absència de pèrdues físiques abans de la recepció.
- CPU i RAM: distingir consum global i consum del procés; els màxims mostrejats poden no capturar tots els pics.
- WER: (substitucions + omissions + insercions) / paraules de referència. Conservar la mateixa normalització i referència quan es comparen configuracions. No extrapolar els resultats de sis gravacions a l'entorn hospitalari real.

## 6. Registre de noves proves

| ID | Data i equip | Resultat (correcte / error / no executat) | Evidència i observacions |
|---|---|---|---|
| VF__ | | | |

No sobreescriviu els resultats històrics. Deseu els nous registres en una carpeta de treball separada i eviteu incloure converses personals o dades de pacients.

## 7. Estat de validació

La compilació original del portable està documentada a EXP08. No s'ha repetit la compilació ni l'execució des de l'estructura d'entrega. Queden pendents la comprovació en maquinari mínim, les sessions prolongades, l'avaluació quantitativa amb converses hospitalàries reals i la revisió final de privacitat i llicències. El prototip és experimental i requereix supervisió humana; no està validat per a ús clínic autònom.
