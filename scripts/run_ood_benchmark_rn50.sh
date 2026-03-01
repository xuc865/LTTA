#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.01) #  0.1 0.05 
for imb in "${imbs[@]}"; do
python main_im.py   --data-root ${EL} \
                    --config configs \
                    --wandb-log \
                    --datasets caltech101/pets/cars/flowers102/food101/aircraft/sun397/dtd/eurosat/ucf101/A/R/V/S \
                    --backbone RN50 \
                    --imb ${imb} 
done
 

imbs=(0.1 0.05 0.01) #   
for imb in "${imbs[@]}"; do
python main_im.py   --data-root ${EL} \
                    --config configs \
                    --wandb-log \
                    --datasets A/R/V/S \
                    --backbone RN50 \
                    --imb ${imb} 
done

# caltech101/pets/cars/flowers102/food101/aircraft/sun397/dtd/eurosat/ucf101/