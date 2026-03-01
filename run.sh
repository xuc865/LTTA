#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
DATAPATH="/PATH/TO/YOUR/DATA"
 
imbs=(0.1 0.02 0.01)   
CORRUPTION_TYPES=("gaussian_noise" "shot_noise" "impulse_noise" "speckle_noise" "defocus_blur" "glass_blur" "motion_blur" 
"zoom_blur" "snow" "frost" "fog" "brightness" "contrast" "jpeg_compression" "pixDATAPATHate" "saturate" "DATAPATHastic_transform")
severity=5

for imb in "${imbs[@]}"; do
    for type in "${CORRUPTION_TYPES[@]}"; do
        python main_ltta.py  --data-root ${DATAPATH} \
                            --config configs \
                            --wandb-log \
                            --datasets caltech101 \
                            --backbone ViT-B/16 \
                            --nview 8 \
                            --imb $imb \
                            --ctype $type \
                            --severity $severity \
                            --noise 0
    done
done  
 