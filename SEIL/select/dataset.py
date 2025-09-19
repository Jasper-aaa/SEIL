import random
import numpy as np
import pickle
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import os
from tqdm import tqdm
from collections import defaultdict,OrderedDict


# Specify the task
from NAME2CLASS import *
Task_map = {
    'libero_10': LIBERO_10,
    'libero_object':LIBERO_OBJECT,
    'libero_spatial':LIBERO_SPATIAL,
    'libero_goal':LIBERO_GOAL,}

class SelectDataset(Dataset):
    def __init__(
        self,
        split,
        path,
        suite,
        expert_shots,
        task,
        save_demo_path=[],
        val_ratio=0.1,
        test_ratio=0.1,
        random_seed=0,
    ):
        super().__init__()

        self.path = path 

        self.test_ratio = test_ratio 
        self.expert_path = os.path.join(self.path,suite)
        self.expert_shots = expert_shots

        self.tasks_pkl= os.listdir(self.expert_path)
        self.task_name = Task_map[task].keys()
        self.class2label = Task_map[task]
        # extend save/expert path to one list
        self._expert_paths = []
        self._save_paths = []

        expert_path_demo = [os.path.join(self.expert_path,task) for task in self.tasks_pkl]
        self._expert_paths.extend(expert_path_demo)

        for path in save_demo_path:
            temp = [os.path.join(path,task) for task in self.tasks_pkl]
            self._save_paths.extend(temp)

        self.expert_sample_set = [] 
        self.val_set = []
        # self.save_sample_set = []
        self.sample_set = []
        self.max_sequence = 0 

        self.transforms = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.ToTensor(),
                ]
            )

        for path in tqdm(self._expert_paths):
            if len(path) == 0:
                continue
            label_name = str(path).split("/")[-1].split(".")[0]
            label = self.class2label[label_name]

            with open(path, 'rb') as f:
                data = pickle.load(f)
                fewshot_actions = data['actions'][:self.expert_shots]
                fewshot_observations = data["observations"][:self.expert_shots]
                val_actions = data['actions'][self.expert_shots+1:self.expert_shots+21]
                val_observations = data["observations"][self.expert_shots+1:self.expert_shots+21]
                
                for actions,observations in zip(fewshot_actions,fewshot_observations):
                    pixel = observations['pixels'][0] # only first frame
                    ego_pixel = observations['pixels_egocentric'][0]
                    if self.max_sequence < len(actions):
                        self.max_sequence = len(actions)
                    # self.sample_set.extend((actions,pixel,ego_pixel,label))
                    self.expert_sample_set.append((actions,pixel,ego_pixel,label))

                for actions,observations in zip(val_actions,val_observations):
                    pixel = observations['pixels'][0] # only first frame
                    ego_pixel = observations['pixels_egocentric'][0]
                    self.val_set.append((actions,pixel,ego_pixel,label)) 

        for path in tqdm(self._save_paths):
            if len(path) == 0:
                continue
            label_name = str(path).split("/")[-1].split(".")[0]
            label = self.class2label[label_name]

            with open(path, 'rb') as f:
                data = pickle.load(f)

                for actions,observations in zip(data['actions'],data["observations"]):
                    pixel = observations['pixels'][0] # only first frame
                    ego_pixel = observations['pixels_egocentric'][0]

                    if self.max_sequence < len(actions):
                        self.max_sequence = len(actions)
                    if len(actions) < 350:
                        self.sample_set.extend((actions,pixel,ego_pixel,label)) 
                    self.sample_set.extend((actions,pixel,ego_pixel,label)) # array,array[128,128,6]
        
        # 划分 train/val/test（
        random.seed(random_seed)
        self.sample_set.extend(self.expert_sample_set)
        random.shuffle(self.sample_set)
        random.shuffle(self.expert_sample_set)
        total = len(self.sample_set)
        # test_size = int(total * test_ratio)
        # val_size = int(total * val_ratio)
        # train_size = total - val_size - test_size
        # train_size = total - val_size

        if split == 'train':
            self.samples = self.sample_set
        elif split == 'val':
            self.samples = self.val_set

        else:
            raise ValueError('split must be train/val/test')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        actions,pixel,_,label = self.samples[idx]
        pixel_aug = self.transforms(pixel)
    
        # ego_pixel_aug = self.transforms(ego_pixel)
        # img = torch.cat([pixel_aug, ego_pixel_aug], axis=0)
        img = pixel_aug
        img = torch.Tensor(pixel_aug)
        actions = torch.from_numpy(actions)

        return actions,img,label

    @property    
    def max_sequence_len(self):
        return self.max_sequence

    @property
    def img_shape(self):
        _,img,_ = self.__getitem__(0)
        return img.shape

    @property
    def total_sample(self):
        return(len(self.sample_set))

class InferenceTool():
    def __init__(
        self,
        save_demo_path=[],
    ):

        self.tasks_pkl= os.listdir(save_demo_path[0])
        self.task_name = LIBERO_10.keys()
        self.class2label = LIBERO_10
        self.selected_data = defaultdict(dict)
        # 'task_emb', 'observations', 'actions', 'states'
        for name in self.task_name:
            self.selected_data[name] = {'observations':[],'actions':[],'states':[],'task_emb':None,'meta_info':None}

        self._save_paths = []

        for path in save_demo_path:
            meta_info = str(path).split("/")[-1]
            temp = [(os.path.join(path,task),meta_info) for task in self.tasks_pkl]
            self._save_paths.extend(temp)

        for path,meta_info in tqdm(self._save_paths):

            label_name = str(path).split("/")[-1].split(".")[0]
            label = self.class2label[label_name]

            with open(path, 'rb') as f:
                data = pickle.load(f)
                actions = [(action,meta_info) for action in data["actions"]]
                self.selected_data[label_name]['observations'].extend(data["observations"])
                # self.selected_data[label_name]['actions'].extend(data["actions"])
                self.selected_data[label_name]['actions'].extend(actions)
                self.selected_data[label_name]['states'].extend(data["states"])
                if self.selected_data[label_name]['task_emb'] is None:
                    self.selected_data[label_name]['task_emb'] = data["task_emb"]

        self.selected_data = OrderedDict(self.selected_data)

    def get_data(self):
        return self.selected_data

    def cls_dist(self):
        cls_dist = {}
        for key,value in self.selected_data.items():
            cls_dist[key] = len(value['actions'])
        return cls_dist


    
if __name__ == "__main__":

    container = InferenceTool(save_demo_path=save_path)
    container.plot_cls_dist()