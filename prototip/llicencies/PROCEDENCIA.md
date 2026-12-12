# Procedència i llicències dels recursos externs

## Components del sistema

- Whisper (OpenAI): llicència MIT.
- Whisper.cpp: llicència MIT.
- GGML: llicència MIT.

Els textos de les llicències s'inclouen en aquesta carpeta.

## Model E52

Model derivat de Whisper large-v3-turbo, adaptat mitjançant
fine-tuning amb LoRA i posteriorment quantitzat a Q5_K.

## MedDialog-CA

Corpus sintètic desenvolupat en el marc del projecte,
mitjançant la traducció al català, la síntesi de veu
i la incorporació de soroll ambiental.

Corpus de referència: MedDialog-Audio.
Autoria i atribució: aline-gassenn (Hugging Face).

Font:
https://huggingface.co/datasets/aline-gassenn/MedDialog-Audio

Llicència declarada del corpus de referència: CC BY-NC 4.0.
https://creativecommons.org/licenses/by-nc/4.0/

S'inclouen sis mostres de MedDialog-CA destinades
a la reproducció dels experiments EXP01, EXP02 i EXP03.

L'entrega té una finalitat acadèmica i no comercial.

## ParlamentParla v3

Corpus de parla catalana del Projecte AINA.

Font i atribució:
https://huggingface.co/datasets/projecte-aina/parlament_parla_v3

Llicència: CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/

S'inclouen tres mostres identificades al fitxer CSV
de referències experimentals. Aquestes mostres van
quedar excloses de l'avaluació per la seva freqüència
de mostreig.

## Conversa simulada PS01_A

Gravació de 180 segons utilitzada per a les proves
de streaming continu, transcripció progressiva
i rendiment del prototip.

## Privacitat

Les transcripcions de converses personals s'han retirat
dels fitxers de resultats distribuïts.

Es conserven les mètriques tècniques i de rendiment.

## Dependències Python

Les dependències i les seves versions s'especifiquen
als fitxers requirements.txt i requirements-build.txt.

## Abast de la verificació

S'han consultat les llicències declarades dels corpus
de referència l'11 de desembre de 2026.

No s'ha verificat exhaustivament la cadena de drets
dels recursos originals, les eines de síntesi de veu,
els sorolls ambientals ni les dependències transitives.

La inclusió dels recursos respon a la finalitat
acadèmica i experimental del projecte.
