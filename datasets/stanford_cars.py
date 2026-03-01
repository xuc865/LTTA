import os

from .oxford_pets import Oxforlttats
from .utils import DatasetBase


template = ['a photo of a {}.',
            'A {} featuring a wide range of color options for easy selection.']

class StanfordCars(DatasetBase):

    dataset_dir = 'stanford_cars'

    def __init__(self, root, imb=None,args=None):
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.split_path = os.path.join(self.dataset_dir, 'split_zhou_StanfordCars.json')
        self.cupl_path = './gpt3_prompts/CuPL_prompts_stanfordcars.json'

        self.template = template

        test = Oxforlttats.read_split(self.split_path, self.dataset_dir)
        imb_ratio = imb
        if imb:
            test, diri = self.gen_imbalanced_data(test, imb_ratio, args=args) 
            self.diri = diri
        super().__init__(test=test)