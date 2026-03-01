#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.1) 
nviews=(1 3 7 15 31 63 127) 
for imb in "${imbs[@]}"; do  
    for nview in "${nviews[@]}"; do
        python main_ltta.py  --data-root ${EL} \
                            --config configs \
                            --wandb-log \
                            --datasets flowers102 \
                            --backbone ViT-B/16 \
                            --imb ${imb} \
                            --nview $nview \
                            --seed 12
    done 
done
# cars/eurosat/
# eurosat/cars/ucf101/caltech101/food101/aircraft/dtd/pets/sun397/R/V/S/A