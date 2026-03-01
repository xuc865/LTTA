#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.1) 
experts=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)
for imb in "${imbs[@]}"; do  
    for expert in "${experts[@]}"; do
        python main_ltta.py  --data-root ${EL} \
                            --config configs \
                            --wandb-log \
                            --datasets dtd  \
                            --backbone ViT-B/16 \
                            --imb ${imb} \
                            --seed 12  \
                            --nview 7 \
                            --expert $expert
    done 
done
# cars/eurosat/
# eurosat/cars/ucf101/caltech101/food101/aircraft/dtd/pets/sun397/R/V/S/A