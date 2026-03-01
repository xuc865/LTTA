#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.1) 
temps=(1 2 4 6 8 10 12 15 18 20)
for imb in "${imbs[@]}"; do  
    for temp in "${temps[@]}"; do
        python main_ltta.py  --data-root ${EL} \
                            --config configs \
                            --wandb-log \
                            --datasets flowers102/pets/ucf101  \
                            --backbone ViT-B/16 \
                            --imb ${imb} \
                            --temp $temp \
                            --seed 12  \
                            --nview 3
    done 
done
# cars/eurosat/
# eurosat/cars/ucf101/caltech101/food101/aircraft/dtd/pets/sun397/R/V/S/A