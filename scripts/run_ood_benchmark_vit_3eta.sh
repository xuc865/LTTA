#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.1) 
etas=(0.2 0.4 0.5 ) # 0.6 0.8 1 1.5 2 3 4 8
for imb in "${imbs[@]}"; do  
    for eta in "${etas[@]}"; do
        python main_ltta.py  --data-root ${EL} \
                            --config configs \
                            --wandb-log \
                            --datasets dtd  \
                            --backbone ViT-B/16 \
                            --imb ${imb} \
                            --seed 12  \
                            --nview 7 \
                            --eta $eta
    done 
done
# cars/eurosat/
# eurosat/cars/ucf101/caltech101/food101/aircraft/dtd/pets/sun397/R/V/S/A