#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.5 0.2 0.1 0.075 0.05 0.025 0.02 0.01)
dropnum=(1) # 1 2 3 4 5 6 7
# temps=(1 2 4 6 8 10 12 15 18 20) # 1 2 3 4 5 6 7
for imb in "${imbs[@]}"; do 
    # for temp in "${temps[@]}"; do 
        for dropna in "${dropnum[@]}"; do
            python main_im.py   --data-root ${EL} \
                                --config configs \
                                --wandb-log \
                                --datasets flowers102  \
                                --backbone ViT-B/16 \
                                --imb ${imb} \
                                --dropnum ${dropna}
        done
    # done
done
# cars/eurosat/
# eurosat/cars/ucf101/caltech101/food101/aircraft/dtd/pets/sun397/R/V/S/A