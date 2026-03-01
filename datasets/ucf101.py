import os

from .utils import DatasetBase

from .oxford_pets import Oxforlttats


template = ['a photo of a person doing {}.']

class UCF101(DatasetBase):

    dataset_dir = 'ucf101'

    def __init__(self, root, imb=None,args=None):
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.image_dir = os.path.join(self.dataset_dir, 'UCF-101-midframes')
        self.split_path = os.path.join(self.dataset_dir, 'split_zhou_UCF101.json')
        self.cupl_path = './gpt3_prompts/CuPL_prompts_ucf101.json'

        self.template = template

        test = Oxforlttats.read_split(self.split_path, self.image_dir)
        imb_ratio = imb
        if imb:
            test, diri = self.gen_imbalanced_data(test, imb_ratio, args=args) 
            self.diri = diri
        super().__init__(test=test)
