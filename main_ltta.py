import random
import argparse
from tqdm import tqdm
from datetime import datetime
from copy import deepcopy

import torch
import torch.nn.functional as F
import operator
import torch.nn as nn
from info_nce import InfoNCE 
import matplotlib.pyplot as plt

import clip
from utils import *

import open_clip


def get_arguments():
    """Get arguments of the test-time adaptation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', dest='config', required=True, help='settings of ltta on specific dataset in yaml format.')
    parser.add_argument('--wandb-log', dest='wandb', action='store_true', help='Whether you want to log to wandb. Include this flag to enable logging.')
    parser.add_argument('--datasets', dest='datasets', type=str, required=True, help="Datasets to process, separated by a slash (/). Example: I/A/V/R/S")
    parser.add_argument('--data-root', dest='data_root', type=str, default='../data/', help='Path to the datasets directory. Default is ../data/')
    parser.add_argument('--backbone', dest='backbone', type=str)
    parser.add_argument('--coop', dest='coop', action='store_true', help='Whether you want to use CoOp weights for initialization.')
    parser.add_argument('--imb', default=0.1, type=float,  help='CLIP model backbone to use: RN50 or ViT-B/16.')
    parser.add_argument('--alpha', default=None, type=float,  help='CLIP model backbone to use: RN50 or ViT-B/16.')
    parser.add_argument('--beta', default=None, type=float,  help='CLIP model backbone to use: RN50 or ViT-B/16.')
    parser.add_argument('--nable', default=None, type=bool,  help='CLIP model backbone to use: RN50 or ViT-B/16.')
    parser.add_argument('--dropnum', default=1, type=int,  help='CLIP model backbone to use: RN50 or ViT-B/16.')
    parser.add_argument('--temp', default=1, type=int,  help='temperature.')
    parser.add_argument('--nview', default=63, type=int,  help='nview.')
    parser.add_argument('--noise', default=0, type=float,  help='noise.')
    parser.add_argument('--seed', default=None, type=int,  help='random seed.')
    parser.add_argument('--eta', default=1, type=float,  help='eta.')
    parser.add_argument('--expert', default=0.5, type=float,  help='eta.')
    parser.add_argument('--leastk', default=0.2, type=float,  help='eta.')
    parser.add_argument('--ctype', default="", type=str,  help='Noise')
    parser.add_argument('--severity', default=0, type=float,  help='Noise') 
    parser.add_argument('--altersample', action="store_true", help='Noise')
    parser.add_argument('--diri', default=0.0, type=float, help='Noise')

    args = parser.parse_args()

    return args

def InfoNCELoss(A, B):
    loss = InfoNCE(temperature=0.01, reduction='mean')
    return loss(A, B)

def update_cache(cache, pred, features_loss, shot_capacity, include_prob_map=False):
    """Update cache with new features and loss, maintaining the maximum shot capacity."""
    with torch.no_grad():
        item = features_loss if not include_prob_map else features_loss[:2] + [features_loss[2]]
        if pred in cache:
            if len(cache[pred]) < shot_capacity:
                cache[pred].append(item)
            elif features_loss[1] < cache[pred][-1][1]:
                cache[pred][-1] = item
            cache[pred] = sorted(cache[pred], key=operator.itemgetter(1))
        else:
            cache[pred] = [item]
        return
  

def cache_key_value(image_features, cache, alpha, beta, clip_weights):
    """Compute logits using positive/negative cache."""
    with torch.no_grad():
        cache_keys = []
        cache_values = []
        all_classes = []
        for class_index in sorted(cache.keys()):
            num_items = len(cache[class_index])
            # Compute the prototype of the class
            image_prototype = torch.zeros_like(image_features)
            for item in cache[class_index]:
                image_prototype += item[0] / num_items
            cache_keys.append(image_prototype)
            cache_values.append(class_index)
            all_classes.append(class_index)

        cache_keys = torch.cat(cache_keys, dim=0).permute(1, 0)
        cache_values = (F.one_hot(torch.Tensor(cache_values).to(torch.int64), num_classes=clip_weights.size(1))).cuda().half() 
        return cache_keys, cache_values, all_classes
    
def compute_negative_cache_logits(image_features, cache, alpha, beta, clip_weights, ext_mask_thresholds=None):
    """Compute logits using positive/negative cache."""
    with torch.no_grad():
        cache_keys = []
        cache_values = []
        for class_index in sorted(cache.keys()):
            for item in cache[class_index]:
                cache_keys.append(item[0])
                if ext_mask_thresholds:
                    cache_values.append(item[2])
                else:
                    cache_values.append(class_index)

        cache_keys = torch.cat(cache_keys, dim=0).permute(1, 0)
        if ext_mask_thresholds:
            cache_values = torch.cat(cache_values, dim=0)
            cache_values = (((cache_values > ext_mask_thresholds[0]) & (cache_values < ext_mask_thresholds[1])).type(torch.int8)).cuda().half()
        else:
            cache_values = (F.one_hot(torch.Tensor(cache_values).to(torch.int64), num_classes=clip_weights.size(1))).cuda().half()

        # affinity = image_features @ cache_keys
        # cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
        return cache_keys, cache_values
      
def compute_cache_logits(image_features, cache_keys, cache_values, alpha, beta, clip_weights):
    affinity = image_features @ cache_keys
    cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
    return alpha * cache_logits 
        
class DeterministicResidue(nn.Module):
    def __init__(self, clip_weights,args ):
        super(DeterministicResidue, self).__init__()
        self.feat_dim, cache_size = clip_weights.shape
        self.cache_size = max(int(args.expert * cache_size), 1) 
        self.residual = nn.Parameter(torch.zeros([self.feat_dim, self.cache_size]).half().cuda(), requires_grad=True) 
        self.attn = None
         
    def forward(self, x, newstuff=None):
        # use query
        if newstuff is not None: 
            residual = self.residual + newstuff.detach()
            # residual = residual / residual.norm(dim=-1, keepdim=True)
        else:
            residual = self.residual 
        attn = torch.einsum("dc,dm->cm",x,residual).softmax(dim=-1)
        self.attn = attn
        result = torch.einsum("cm,dm->dc",attn,residual)
        
        new_det_cache_keys = x.clone() + result 
        new_det_cache_keys = F.normalize(new_det_cache_keys, dim=0)
        return new_det_cache_keys

    def reverse_attn(self, x, newstuff=None):
        # use query
        if newstuff is not None: 
            residual = self.residual + newstuff.detach()
            # residual = residual / residual.norm(dim=-1, keepdim=True)
        else:
            residual = self.residual
        attn = torch.einsum("dm,dc->mc",residual,x).softmax(dim=-1)
         
        return attn.mean(dim=0), binr(attn).mean(dim=0)


def binr(X):
    max_idx = X.argmax(dim=1, keepdim=True) 
    binary = torch.zeros_like(X) 
    binary.scatter_(1, max_idx, 1) 
    return binary

import torch
from sklearn.metrics import f1_score 

class SmoothCrossEntropy(nn.Module):
    def __init__(self, alpha=0.0):
        super(SmoothCrossEntropy, self).__init__()
        self.alpha = alpha

    def forward(self, logits, labels):
        num_classes = logits.shape[-1]
        alpha_div_k = self.alpha / num_classes
        target_probs = F.one_hot(labels, num_classes=num_classes).float() * \
            (1. - self.alpha) + alpha_div_k
        loss = -(target_probs * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
        return loss.mean()

def run_test_ltta(det_cfg, ext_cfg, lr_cfg, loader, clip_model, clip_weights, dataset_name, args, enable_bem, alpha=None, beta=None, det_able=None, num_samples=None):  
    fas = []
    with torch.cuda.amp.autocast():
        det_cache, accuracies, macro = {}, [], []
        ext_cache = {}
        det_enabled = True
        
        # Unpack all hyperparameters 
        if det_enabled:
            det_params = {k: det_cfg[k] for k in ['shot_capacity', 'alpha', 'beta']} 
            ext_params = {k: ext_cfg[k] for k in ['shot_capacity', 'alpha', 'beta', 'entropy_threshold', 'mask_threshold']}
        
        clip_weights_global = clip_weights.clone()
        num_avg = 0  
        global_stuff = torch.zeros([clip_weights.shape[0], max(int(clip_weights.shape[-1]*args.expert), 1)]).half().cuda()
        initas = False
        all_logits = []
        all_targets = [] 
        m_alpha, m_beta = det_params['alpha'], det_params['beta']
        if alpha is not None and beta is not None:
            m_alpha = alpha
            m_beta = beta
        # Test-time adaptation
        labi = []
        for i, (images, target) in enumerate(tqdm(loader, desc='Processed test images: ')):
            labi.append(target.item())
            clip_weights_local = clip_weights_global.clone().detach() 
            new_clip_weights = clip_weights_local

            det_cache_residue = DeterministicResidue(clip_weights,args)  
            image_features_x, clip_logits, entropy, prob_map, pred, A_final, loss_final, A_prob_map, A_pred, A_image_features = get_clip_logits(images, clip_model, new_clip_weights, args)
            target = target.cuda() 
            # if det_enabled:
            entropy = get_entropy(entropy, clip_weights)
            update_cache(det_cache, pred, [image_features_x, entropy], det_params['shot_capacity'])
            det_cache_keys, det_cache_values, all_classes = cache_key_value(image_features_x, det_cache, m_alpha, m_beta, clip_weights)
              
            if A_image_features is not None:
                update_cache(ext_cache, A_pred, [A_image_features, loss_final, A_prob_map], ext_params['shot_capacity'], True) 
                aaakeys, aaavalues = compute_negative_cache_logits(image_features_x, ext_cache, ext_params['alpha'], ext_params['beta'], clip_weights, (ext_params['mask_threshold']['lower'], ext_params['mask_threshold']['upper'])) 
            
            steps = 1 # Update step, set to 1 in default
            for j in range(steps):
                new_clip_weights = clip_weights_local
                final_logits = clip_logits.clone()
                if det_cache:
                    new_det_cache_keys = det_cache_residue(det_cache_keys, newstuff=global_stuff) 
                    final_logits += compute_cache_logits(image_features_x, new_det_cache_keys, det_cache_values,  m_alpha, m_beta, clip_weights)  
                    if ext_cache:
                        new_aaakeys = det_cache_residue(aaakeys, newstuff=global_stuff) 
                        final_logits -= compute_cache_logits(image_features_x, new_aaakeys, aaavalues, ext_params['alpha'], ext_params['beta'], clip_weights)
 
                    loss = avg_entropy(final_logits, enable_bem, num_samples, temp=args.temp)  
                    '''
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True) 
                    clip_logits = 100. * image_features @ clip_weights
                    '''
                    ifea1, inat1 = det_cache_residue.reverse_attn(det_cache_keys, newstuff=global_stuff)
                    # ifea1 = ifea1 / ifea1.norm(dim=-1, keepdim=True) 
                    # clip1 = ifea1.T @ clip_weights
                    if ext_cache:
                        ifea2, inat2 = det_cache_residue.reverse_attn(aaakeys, newstuff=global_stuff)
                        # ifea2 = ifea2 / ifea2.norm(dim=-1, keepdim=True) 
                        # clip2 = ifea2.T @ clip_weights 
                        weights = args.eta
                        loss += (ifea1 * inat1).sum() * weights
                        loss += (ifea2 * inat2).sum() * weights
                else:
                    loss = avg_entropy(final_logits, enable_bem, num_samples, temp=args.temp)
                
                lr_text = lr_cfg['text']
                lr_image = lr_cfg['image'] * 5
                if det_enabled and det_cache:
                    optimizer = torch.optim.AdamW([ 
                        {'params': det_cache_residue.parameters(), 'lr': lr_image, 'eps': 1e-3, 'weight_decay': 1e-1}
                        ])
                else:
                    pass

                optimizer.zero_grad()
                if j == steps - 1:
                    loss.backward()
                else:
                    loss.backward(retain_graph=True)
                optimizer.step()

            # Actual inference
            if det_enabled and det_cache:
                det_cache_residue.eval()

            with torch.no_grad():
                new_clip_weights = clip_weights_local
                if dataset_name == 'A':
                    image_features, clip_logits, _, _, _ = get_clip_logits(images, clip_model, new_clip_weights, args)
                else:
                    image_features, clip_logits, _, _, _ = get_clip_logits(images[0], clip_model, new_clip_weights, args)
                final_logits = clip_logits.clone()
                if det_cache:
                    new_det_cache_keys = det_cache_residue(det_cache_keys, newstuff=global_stuff) 
                    final_logits += compute_cache_logits(image_features, new_det_cache_keys, det_cache_values,  m_alpha, m_beta, clip_weights)   
                
                    if ext_cache:
                        new_aaakeys = det_cache_residue(aaakeys, newstuff=global_stuff) 
                        # final_logits -= compute_cache_logits(image_features, new_aaakeys, aaavalues, ext_params['alpha'], ext_params['beta'], clip_weights)
                        final_logits -= compute_cache_logits(image_features, new_aaakeys, aaavalues, ext_params['alpha'], ext_params['beta'], clip_weights)
                
                    
                acc = cls_acc(final_logits, target.cuda())  
                accuracies.append(acc)
                all_logits.append(final_logits)
                all_targets.append(target.cuda()) 
                # wandb.log({"Averaged test accuracy": sum(accuracies)/len(accuracies)}, commit=True)
                
                logits_cat = torch.cat(all_logits, dim=0)
                targets_cat = torch.cat(all_targets, dim=0)
                preds = torch.argmax(logits_cat, dim=1).detach().cpu().numpy()
                targs = targets_cat.detach().cpu().numpy()
                cur_macro_f1 = f1_score(targs, preds, average='macro')
                
                fas.append([sum(accuracies)/len(accuracies), cur_macro_f1])
                loss = avg_entropy(final_logits, temp=args.temp)
                
                # Global update step: textual prototype evolution
                # lam = 0.99
                # clip_weights_global = sum([w * clip for w, clip in zip(weights, all_clip_weights)])
                if True: # get_entropy(loss, clip_weights) < 0.1: 
                    num_avg += 1
                    clip_weights_global = clip_weights_global * (num_avg / (num_avg + 1)) + new_clip_weights * (1 / (num_avg + 1)) 
                    if not initas:
                        global_stuff = det_cache_residue.residual.detach()
                    else:
                        global_stuff = (num_avg / (num_avg + 1)) + det_cache_residue.residual.detach() * (1 / (num_avg + 1)) 
        
            if i % 50 == 0:   
                print("---- LTTA3's test accuracy: {:.2f}. ----".format(sum(accuracies)/len(accuracies))) 
                logits_cat = torch.cat(all_logits, dim=0)
                targets_cat = torch.cat(all_targets, dim=0)
                preds = torch.argmax(logits_cat, dim=1).detach().cpu().numpy()
                targs = targets_cat.detach().cpu().numpy()
                cur_macro_f1 = f1_score(targs, preds, average='macro')
                print(f"[Step {i}] Current Macro-F1: {cur_macro_f1:.4f}")   
                print("\n")         
     
        logits_cat = torch.cat(all_logits, dim=0)
        targets_cat = torch.cat(all_targets, dim=0)
        preds = torch.argmax(logits_cat, dim=1).detach().cpu().numpy()
        targs = targets_cat.detach().cpu().numpy()
        total_head_acc, total_tail_acc = head_tail_accuracy(preds=torch.from_numpy(preds), target=torch.from_numpy(targs))
        total_macro_f1 = f1_score(targs, preds, average='macro') 
        print(f"Total Macro-F1 after training: {total_macro_f1:.4f}")   
    
    with open("/root/dcx/Hohenstaufen/imsample.txt","a") as f:   
        f.write(str(labi)+'\n')
    f.close()
                
    print("---- LTTA3's test accuracy: {:.2f}. ----\n".format(sum(accuracies)/len(accuracies)))   
    with open("/root/dcx/Hohenstaufen/ltta3na.txt","a") as f:
        f.write("KK {} DATASET: {}, ctype: {} LEASTK:{}, EXPERT:{} ETA:{} SEED:{} ALPHA:{} BETA:{} IMB: {}, ACC {}".format(args.backbone, dataset_name, args.ctype, args.leastk, args.expert, args.eta, args.seed, args.alpha, args.beta, args.imb, sum(accuracies)/len(accuracies))+'\n')
        f.write(f"DATASET: {dataset_name}, NOISE:{args.noise} NVIEW:{args.nview} DROPNUM:{args.dropnum} TEMP:{args.temp} IMB: {args.imb}, Total Macro-F1 after training: {total_macro_f1:.4f}, Head Acc after training: {total_head_acc:.4f} Tail Acc after Training: {total_tail_acc:.4f}"+'\n\n')
         
    return sum(accuracies)/len(accuracies)
 
def head_tail_accuracy(preds: torch.Tensor, target: torch.Tensor):
    classes, counts = target.unique(return_counts=True)
    num_classes = len(classes)
    sorted_counts, sorted_indices = torch.sort(counts, descending=True)
    head_size = max(1, int(0.2 * num_classes))
    head_classes = classes[sorted_indices[:head_size]]
    tail_classes = classes[sorted_indices[head_size:]]

    head_mask = torch.isin(target, head_classes)
    tail_mask = torch.isin(target, tail_classes)

    head_correct = (preds[head_mask] == target[head_mask]).sum().item()
    tail_correct = (preds[tail_mask] == target[tail_mask]).sum().item()

    head_total = head_mask.sum().item()
    tail_total = tail_mask.sum().item()

    head_acc = head_correct / head_total if head_total > 0 else 0.0
    tail_acc = tail_correct / tail_total if tail_total > 0 else 0.0

    return head_acc, tail_acc

def main():
    args = get_arguments()
    config_path = args.config

    # Initialize CLIP model
    if args.backbone == 'S':
        clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-16-SigLIP-256', pretrained="/data_disk/wx/xc/Pretrained/S/open_clip_pytorch_model.bin") # 
    elif args.backbone == 'META':
        clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-bigG-14', pretrained="/data_disk/wx/xc/Pretrained/META/G14_fullcc2.5b.pt") # hf-hub:laion/CLIP-ViT-L-14-laion2B-s32B-b82K
    elif args.backbone == 'H':
        clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-H-14', pretrained="/data_disk/wx/xc/Pretrained/VITH/open_clip_pytorch_model.bin") # hf-hub:laion/CLIP-ViT-L-14-laion2B-s32B-b82K
    else:
        clip_model, preprocess = clip.load(args.backbone, args=args)
    clip_model.eval()
    clip_model = clip_model.cuda()

    if args.wandb:
        date = datetime.now().strftime("%b%d_%H-%M-%S")
        group_name = f"{args.backbone}_{args.datasets}_{date}"
    
    # Run ltta on each dataset
    datasets = args.datasets.split('/')
    for dataset_name in datasets:
        # Set random seed
        random.seed(1 if args.seed is None else args.seed) 
        torch.manual_seed(1 if args.seed is None else args.seed)
        print(f"Processing {dataset_name} dataset.")
        
        cfg = get_config_file(config_path, dataset_name)
        print("\nRunning dataset configurations:")
        print(cfg, "\n")
        print(args.coop)
        print(args.backbone)
        
        test_loader, classnames, template, cupl_path, enable_bem = build_test_data_loader(dataset_name, args.data_root, preprocess, imb=args.imb, args=args)
        clip_weights = clip_classifier(classnames, template, cupl_path, clip_model, args.coop, args.backbone)

        # if args.wandb: 
        #     run_name = f"{dataset_name}"
        #     run = wandb.init(project="ETTA-CLIP", config=cfg, group=group_name, name=run_name)

        acc = run_test_ltta(cfg['positive'], cfg['negative'], cfg['learning_rate'], test_loader, clip_model, clip_weights, dataset_name, args, enable_bem, args.alpha, args.beta, args.nable, args.dropnum)

        # if args.wandb:
        #     wandb.log({f"{dataset_name}": acc})
        #     print({f"{dataset_name}": acc})
        #     run.finish()

if __name__ == "__main__":
    main()