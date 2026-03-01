#!/bin/bash
export CUDA_VISIBLE_DEVICES=$1
EL="/opt/data/private/TIP-data"

imbs=(0.1) # 0.5 0.2 0.075 0.05 0.025 0.02 0.01
dropnum=(1) # 
noises=(0.4) # 0.02 0.04 0.08 0.15  0.1 0.2 
for imb in "${imbs[@]}"; do 
    for noise in "${noises[@]}"; do 
        for dropna in "${dropnum[@]}"; do
            python main_ltta.py   --data-root ${EL} \
                                --config configs \
                                --wandb-log \
                                --datasets ucf101  \
                                --backbone ViT-B/16 \
                                --imb ${imb} \
                                --noise ${noise} \
                                --nview 7
        done
    done
done
# cars/eurosat/
# cars//