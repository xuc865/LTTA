#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
DATAPATH="/opt/data/private/TIP-data"

# imb defined here is the reversed of imbalance ratio.
imbs=(0.1 0.05 0.01)  
# corruption setting 
CORRUPTION_TYPES=("gaussian_noise" "shot_noise" "impulse_noise" "speckle_noise" "defocus_blur" "glass_blur" "motion_blur" 
"zoom_blur" "snow" "frost" "fog" "brightness" "contrast" "jpeg_compression" "pixDATAPATHate" "saturate" "DATAPATHastic_transform")
severity=5

for imb in "${imbs[@]}"; do
    for type in "${CORRUPTION_TYPES[@]}"; do
        python main_ltta.py  --data-root ${DATAPATH} \
                            --config configs \
                            --wandb-log \
                            --datasets flowers102/caltech101/pets/cars/food101/aircraft/sun397//eurosat/ucf101/caltech101 \
                            --backbone ViT-B/16 \
                            --nview 8 \
                            --imb $imb \
                            --ctype $type \
                            --severity $severity \
                            --noise 0
    done
done  
 