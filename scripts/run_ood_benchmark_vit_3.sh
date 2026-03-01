#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.1) 
dropnum=(1 2 3 4 5 6 7 8) 
for imb in "${imbs[@]}"; do  
    for dropna in "${dropnum[@]}"; do
        python main_ltta.py  --data-root ${EL} \
                            --config configs \
                            --wandb-log \
                            --datasets flowers102/pets/ucf101  \
                            --backbone ViT-B/16 \
                            --imb ${imb} \
                            --nview 7 \
                            --dropnum ${dropna}
    done 
done
# cars/eurosat/
# eurosat/cars/ucf101/caltech101/food101/aircraft/dtd/pets/sun397/R/V/S/A