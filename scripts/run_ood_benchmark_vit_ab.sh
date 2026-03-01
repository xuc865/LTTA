#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

count=0
imbs=(0.1) # 0.05 0.01
alphas=(1 2 3 4 5 6 8 10)
betas=(1 2 4 6 8 10)
for imb in "${imbs[@]}"; do
    for alp in "${alphas[@]}"; do
        for bet in "${betas[@]}"; do

            ((count++))
            if [ $count -ge 11 ]; then
            python main_im.py   --data-root ${EL} \
                                --config configs \
                                --wandb-log \
                                --datasets flowers102 \
                                --backbone ViT-B/16 \
                                --alpha $alp \
                                --beta $bet \
                                --imb ${imb}
            fi

        done
    done
done
# /eurosat/cars/ucf101/caltech101/food101/A/aircraft/dtd/pets/sun397/R/V/S