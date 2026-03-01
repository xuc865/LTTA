#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.01 0.05 0.1) #  
for imb in "${imbs[@]}"; do 
    python main_im.py   --data-root ${EL} \
                        --config configs \
                        --wandb-log \
                        --datasets A/R/V/S \
                        --backbone ViT-B/16 \
                        --imb ${imb}
done
# /eurosat/cars/ucf101/caltech101/food101/aircraft/dtd/pets/sun397/