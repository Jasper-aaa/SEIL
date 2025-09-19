import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from dataset import InferenceTool
import os
from tqdm import tqdm
import wandb
from model import DecisionTransformer,SeqClassifier
from collate_function import collate_fn
from NAME2CLASS import LIBERO_10
# from utils import draw_hist,sub_plot,draw_cls_dist_accuracy
import pickle

def save(data,cls,save_idx,cfg):
    
    save_dict = {'observations':[],'actions':[],'states':[],'task_embed':data[cls]["task_emb"]}
    
    assert cfg.select_mode in ["ascending","descending","divided"]
    if cfg.select_mode == "random":
        pass

    elif cfg.select_mode == "ascending":
        sort = sorted(save_idx, key=lambda x: x[1])
        final_idx = [idx for idx, score in sort][:cfg.num_to_save]

    elif cfg.select_mode == "descending":
        sort = sorted(save_idx, key=lambda x: x[1],reverse=True)
        final_idx = [idx for idx, score in sort][:cfg.num_to_save]

    elif cfg.select_mode == "threshold":
        final_idx = [idx for idx, score in save_idx if score > cfg.threshold][:cfg.num_to_save]

    elif cfg.select_mode == "divided":
        num = cfg.num_to_save // 2
        as_sort = sorted(save_idx, key=lambda x: x[1])
        as_idx = [idx for idx, score in as_sort][:num]
        de_sort = sorted(save_idx, key=lambda x: x[1],reverse=True)
        de_idx = [idx for idx, score in de_sort][:num]
        final_idx = as_idx + de_idx

    for idx,(actions,observation,state) in enumerate(zip(data[cls]["actions"],data[cls]["observations"],data[cls]["states"])):
        if idx in final_idx:
            action,meta_info = actions
            save_dict['observations'].append(observation)
            save_dict['actions'].append(action)
            save_dict['states'].append(state)

    os.makedirs(cfg.save_dir, exist_ok=True)
    with open(os.path.join(cfg.save_dir,f'{cls}.pkl'), 'wb') as f:
        pickle.dump(save_dict, f)

    return len(final_idx) 

@hydra.main(config_path=".", config_name="config_inf")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    
    torch.manual_seed(cfg.seed)

    data = InferenceTool(cfg.inf_demo_path).get_data()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(cfg.output_dir, exist_ok=True)

    model = SeqClassifier(
        input_dim=cfg.model.action_dim, 
        embedding_dim=128, 
        hidden_dim=cfg.model.h_dim, 
        n_layers=cfg.model.n_blocks, 
        dropout=cfg.model.drop_p,
        num_cls=cfg.model.num_cls
    ).to(device)

    model.load_state_dict(torch.load(cfg.model_weight))
    model.eval()
    test_result_dict = {cls: {'test_acc':0,'confidence_score':[],'num_demo':0,'num_save_demo':0} for cls in LIBERO_10.keys()}
    
    for cls in data.keys():
        test_total, test_correct = 0, 0.0
        confidence_score = []
        print("inferencing task {}".format(cls))
        label = torch.tensor(LIBERO_10[cls],dtype=torch.long).to(device).unsqueeze(0)
        save_idx = []
        # for idx,action in tqdm(enumerate(data[cls]["actions"])):
        for idx,(action,meta_info) in tqdm(enumerate(data[cls]["actions"])):
            with torch.no_grad():
                # import pdb
                # pdb.set_trace()
                action= torch.as_tensor(action, dtype=torch.float32).to(device).unsqueeze(0)
                logits = model(action)
                scores = torch.softmax(logits, dim=1)
                score = scores[0,label].item()

                preds = logits.argmax(dim=1)
                test_correct += (preds == label).sum().item()
                test_total += action.size(0)
                # confidence_score.append(score)
                confidence_score.append((score,meta_info))
                save_idx.append((idx,score))
        test_acc = test_correct / test_total
        test_result_dict[cls]['test_acc'] = test_acc
        # test_result_dict[cls]['num_save_demo'] = len(save_idx)
        test_result_dict[cls]['confidence_score'].extend(confidence_score) 
        test_result_dict[cls]['num_demo'] = test_total
    # save
        test_result_dict[cls]['num_save_demo'] = save(data,cls,save_idx,cfg)
    with open(os.path.join(cfg.output_dir,'test_result_dict.pkl'), 'wb') as f:
        pickle.dump(test_result_dict, f)


if __name__ == "__main__":
    main()