# Manual: com tirar els experiments de la memòria

Les ordres de cada experiment. El que n'ha de sortir és a la memòria. Els camins són els del servidor del laboratori.

## Preparació

```bash
cd asr-noisy-hospital                      # la carpeta d'aquest repositori
source /opt/asr/venv/bin/activate
X=/srv/lab/resultats/pau/experiments       # els originals: només es llegeixen
R=/srv/lab/resultats/reproduccio           # on van els resultats nous
I35=$X/E35_lora_corpus_complet_20261020/private/index_100pc_hospital.csv
S35=$X/E35_lora_corpus_complet_20261020/private/lora/split.json
M70=$X/E46_cerca_hiperparametres_20261023/private/index_m70.csv
S46=$X/E46_cerca_hiperparametres_20261023/private/split.json
CATPARLA=/opt/models/locals/whisper-large-v3-ca-3catparla_6e07d3a
RECEPTA="--lr 0.00014381872209915216 --r 128 --batch_size 8 --acumula 2 --valida_cada 500 --valida_n 1001 --valida_lot 16 --desa_cada 250 --escalfament 0.1 --retall 0.0 --dropout_lora 0.05"
TOTS="--moduls q_proj,k_proj,v_proj,out_proj,fc1,fc2"
ATENCIO="--moduls q_proj,k_proj,v_proj,out_proj"
```

Cada ordre amb la seva `--sortida` (si la carpeta ja té resultats, l'ordre els reprèn) i una sola feina de GPU alhora.

## Experiment 1. Models de control i mides

```bash
HF_HUB_OFFLINE=0 python main.py --index /opt/datasets/meddialog/index_30pc_hospital.csv --sortida $R/exp1/30pc.csv
python main.py --index $I35 --split $S35 --models tiny,small,medium,turbo,large-v3 --sortida $R/exp1/mides.csv
```

## Experiment 2. Primer entrenament

```bash
python entrenar.py --index /opt/datasets/meddialog/index_30pc_hospital.csv --lr 1e-3 --sortida $R/exp2/lr1e-3
python entrenar.py --index /opt/datasets/meddialog/index_30pc_hospital.csv --lr 1e-5 --max_passos 500 --valida_cada 50 --sortida $R/exp2/lr1e-5
```

## Experiment 3. Corpus sencer, bucles i guardià

```bash
python entrenar.py --index $I35 --valida_cada 500 --sortida $R/exp3/E35
python main.py --index $I35 --split $S35 --models large-v3 --sortida $R/exp3/base.csv
python main.py --index $I35 --split $S35 --models large-v3 --adaptador $R/exp3/E35/adaptador --sortida $R/exp3/lora.csv
python main.py --index $I35 --split $S35 --models large-v3 --adaptador $R/exp3/E35/adaptador --guardia --sortida $R/exp3/guardia.csv
python entrenar.py --index $I35 --valida_cada 500 --marques_temps --sortida $R/exp3/E39   # s'atura després de la validació del pas 4.000
```

## Experiment 4. Dades en català

```bash
E36=$X/E36_lora_fleurs_20261021/private
python entrenar.py --index $E36/index_fleurs.csv --split_fitxer $E36/split_fleurs.json --adaptador_inicial $R/exp3/E35/adaptador --valida_cada 100 --sortida $R/exp4/E36
for e in "E41_lora_catala_medic_20261022 2400" "E42_lora_catala_commonvoice_20261022 1750" "E43_lora_catala_meitat_20261022 2500"; do
    set -- $e; D=$X/$1/private
    python entrenar.py --index $D/index.csv --split_fitxer $D/split.json --adaptador_inicial $R/exp4/E36/adaptador --valida_cada 250 --max_passos $2 --sortida $R/exp4/${1%%_*}
done
P=$X/E43_lora_catala_meitat_20261022/private
for p in meddialog_ca salut_real youtube; do
    python main.py --index $P/prova_$p.csv --models large-v3 --sortida $R/exp4/original_$p.csv
    for e in E41 E42 E43; do python main.py --index $P/prova_$p.csv --models large-v3 --adaptador $R/exp4/$e/adaptador --sortida $R/exp4/${e}_$p.csv; done
done
for e in E41 E42 E43; do python main.py --index $I35 --split $S35 --models large-v3 --adaptador $R/exp4/$e/adaptador --sortida $R/exp4/${e}_angles.csv; done
```

## Experiment 5. Cerca d'hiperparàmetres

```bash
python cerca.py --fase 1 --index "$X/E46_cerca_hiperparametres_20261023/private/index_{barreja}.csv" --split_fitxer $S46 --adaptador_e36 $R/exp4/E36/adaptador --sortida $R/exp5
python cerca.py --fase 2 --index "$X/E46_cerca_hiperparametres_20261023/private/index_{barreja}.csv" --split_fitxer $S46 --sortida $R/exp5
python cerca.py --fase 3 --index "$X/E46_cerca_hiperparametres_20261023/private/index_{barreja}.csv" --split_fitxer $S46 --sortida $R/exp5
python entrenar.py --index $M70 --split_fitxer $S46 --max_passos 2500 $TOTS $RECEPTA --exclou fleurs --sortida $R/exp5/tots_2500
```

## Experiment 6. Model de partida i millor model català

```bash
python entrenar.py --model large-v3  --index $M70 --split_fitxer $S46 --max_passos 2500 $ATENCIO $RECEPTA --exclou fleurs --sortida $R/exp6/large-v3_atencio
python entrenar.py --model large-v3  --index $M70 --split_fitxer $S46 --max_passos 5000 $TOTS $RECEPTA --exclou fleurs --sortida $R/exp6/large-v3_tots
python entrenar.py --model turbo     --index $M70 --split_fitxer $S46 --max_passos 2500 $ATENCIO $RECEPTA --exclou fleurs --sortida $R/exp6/E48
python entrenar.py --model $CATPARLA --index $M70 --split_fitxer $S46 --max_passos 2500 $ATENCIO $RECEPTA --exclou fleurs --sortida $R/exp6/E49
python entrenar.py --model $CATPARLA --index $M70 --split_fitxer $S46 --max_passos 5000 $TOTS $RECEPTA --exclou fleurs --sortida $R/exp6/E50
python entrenar.py --model turbo     --index $M70 --split_fitxer $S46 --max_passos 5000 $TOTS $RECEPTA --exclou fleurs --sortida $R/exp6/E52
E56=$X/E56_3catparla_10000_ordres_20261025/private/ordres
python entrenar.py --model $CATPARLA --index $E56/index_m70_ordres.csv --split_fitxer $E56/split_ordres.json --max_passos 10000 --epochs 5 $TOTS $RECEPTA --exclou fleurs --sortida $R/exp6/E56
python entrenar.py --model BSC-LT/whisper-large-v3-LoS --index $M70 --split_fitxer $S46 --max_passos 1 $RECEPTA --exclou fleurs --sortida $R/exp6/LoS
```

## Experiment 7. Mides i velocitat

```bash
python entrenar.py --model large-v3 --index $I35 --split_fitxer $S35 --max_passos 5000 $TOTS $RECEPTA --sortida $R/exp7/E53
python main.py --index $I35 --split $S35 --models large-v3 --adaptador $R/exp7/E53/adaptador --sortida $R/exp7/E53.csv
for m in "large-v3 E58" "turbo E59" "medium E64" "small E62"; do
    set -- $m; python entrenar.py --model $1 --index $I35 --split_fitxer $S35 --max_passos 10000 --epochs 3 $TOTS $RECEPTA --sortida $R/exp7/$2
done
python entrenar.py --model tiny --index $I35 --split_fitxer $S35 --max_passos 10000 --epochs 3 $TOTS $RECEPTA --lr 3.595468052478804e-05 --sortida $R/exp7/E66
for m in "large-v3 E58" "turbo E59" "medium E64" "small E62" "tiny E66"; do
    set -- $m; python main.py --index $I35 --split $S35 --models $1 --adaptador $R/exp7/$2/adaptador --sortida $R/exp7/$2.csv
done
```

## Experiment 8. Catastrophic forgetting

```bash
O=$X/E69_oblit_catala_castella_20261028/private/index_oblit_ca_es.csv
for m in "large-v3 E58" "turbo E59" "medium E64" "small E62" "tiny E66"; do
    set -- $m
    python main.py --index $O --models $1 --sortida $R/exp8/$1_original.csv
    python main.py --index $O --models $1 --adaptador $R/exp7/$2/adaptador --sortida $R/exp8/$1_$2.csv
done
python main.py --index /srv/lab/dades_oblit_en/index_oblit.csv --models large-v3 --sortida $R/exp8/general_original.csv
python main.py --index /srv/lab/dades_oblit_en/index_oblit.csv --models large-v3 --adaptador $R/exp7/E58/adaptador --sortida $R/exp8/general_E58.csv
python main.py --index /srv/lab/dades_oblit_en/index_oblit.csv --models large-v3 --adaptador $R/exp3/E35/adaptador --sortida $R/exp8/general_E35.csv
```

## Experiments 9 i 10. Prototip

El prototip (captura i interfície) és un altre programa. El seu model, l'E52 fusionat i quantitzat a Q5_K:

```bash
python exporta.py --model turbo --adaptador $R/exp6/E52/adaptador --sortida $R/exp9/E52_fusionat
# Al repositori de whisper.cpp (cal també una còpia del repositori openai/whisper, pels filtres Mel)
python models/convert-h5-to-ggml.py $R/exp9/E52_fusionat ../whisper $R/exp9
./build/bin/quantize $R/exp9/ggml-model.bin $R/exp9/ggml-model-q5_k.bin q5_k
```
