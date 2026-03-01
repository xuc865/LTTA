import os

from .utils import DatasetBase
from .oxford_pets import Oxforlttats

template = ['a photo of {}, a type of food.']

class Food101(DatasetBase):

    dataset_dir = 'food-101'

    def __init__(self, root,imb=None,args=None):
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.image_dir = os.path.join(self.dataset_dir, 'images')
        self.split_path = os.path.join(self.dataset_dir, 'split_zhou_Food101.json')
        self.cupl_path = './gpt3_prompts/CuPL_prompts_food101.json'
        
        self.template = template

        test = Oxforlttats.read_split(self.split_path, self.image_dir)
        imb_ratio = imb
        if imb:
            test, diri = self.gen_imbalanced_data(test, imb_ratio, args=args) 
            self.diri = diri
        super().__init__(test=test)