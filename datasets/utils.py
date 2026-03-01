import os
import os.path as osp
import tarfile
import zipfile
from collections import defaultdict
import gdown
import json
import torch
from torch.utils.data import Dataset as TorchDataset
import torchvision.transforms as T
from PIL import Image
from collections import Counter
import numpy as np
import torchvision.transforms as transforms
from datasets.augmix_ops import augmentations


def listdir_nohidden(path, sort=False):
    """List non-hidden items in a directory.
    Args:
         path (str): directory path.
         sort (bool): sort the items.
    """
    items = [f for f in os.listdir(path) if not f.startswith(".")]
    if sort:
        items.sort()
    return items

def read_json(fpath):
    """Read json file from a path."""
    with open(fpath, 'r') as f:
        obj = json.load(f)
    return obj


def write_json(obj, fpath):
    """Writes to a json file."""
    if not osp.exists(osp.dirname(fpath)):
        os.makedirs(osp.dirname(fpath))
    with open(fpath, 'w') as f:
        json.dump(obj, f, indent=4, separators=(',', ': '))


def read_image(path):
    """Read image from path using ``PIL.Image``.

    Args:
        path (str): path to an image.

    Returns:
        PIL image
    """
    if not osp.exists(path):
        raise IOError('No file exists at {}'.format(path))

    while True:
        try:
            img = Image.open(path).convert('RGB')
            return img
        except IOError:
            print(
                'Cannot read image from {}, '
                'probably due to heavy IO. Will re-try'.format(path)
            )


def listdir_nohidden(path, sort=False):
    """List non-hidden items in a directory.

    Args:
         path (str): directory path.
         sort (bool): sort the items.
    """
    items = [f for f in os.listdir(path) if not f.startswith('.') and 'sh' not in f]
    if sort:
        items.sort()
    return items


class Datum:
    """Data instance which defines the basic attributes.

    Args:
        impath (str): image path.
        label (int): class label.
        domain (int): domain label.
        classname (str): class name.
    """

    def __init__(self, impath='', label=0, domain=-1, classname=''):
        assert isinstance(impath, str)
        assert isinstance(label, int)
        assert isinstance(domain, int)
        assert isinstance(classname, str)

        self._impath = impath
        self._label = label
        self._domain = domain
        self._classname = classname

    @property
    def impath(self):
        return self._impath

    @property
    def label(self):
        return self._label

    @property
    def domain(self):
        return self._domain

    @property
    def classname(self):
        return self._classname


class DatasetBase:
    """A unified dataset class for
    1) domain adaptation
    2) domain generalization
    3) semi-supervised learning
    """
    dataset_dir = '' # the directory where the dataset is stored
    domains = [] # string names of all domains

    def __init__(self, train_x=None, train_u=None, val=None, test=None):
        self._train_x = train_x # labeled training data
        self._train_u = train_u # unlabeled training data (optional)
        self._val = val # validation data (optional)
        self._test = test # test data

        self._num_classes = self.get_num_classes(test)
        self._lab2cname, self._classnames = self.get_lab2cname(test)

    # @staticmethod
    def gen_imbalanced_data(self, train, imb_ratio, imb_type='exp', args=None):
        if (imb_ratio == 1.0):
            return train
        print(len(train),"before number")
        labels = []
        for item in train:
            label = item.label
            labels.append(label)
        
        labels_np = np.array(labels, dtype=np.int64)
        classes = np.unique(labels)
        cls_num = len(classes)

        # Calculate a list of pairs (label, class_size), where class_size is the number of samples of that label
        # Sort the list according to class_size, descendingly, E.g. [(2, 7), (0, 5), (1, 3)]  
        
        label_count = Counter(labels).most_common(cls_num)        
        # print(label_count)

        _, img_max = label_count[0]

        # Use img_max to calculate img_num_per_cls, E.g. [7, 4, 1] 
        img_num_per_cls = []
        if imb_type == 'exp':
            for cls_idx in range(cls_num): # 1000 x 0.01^()
                num = max(img_max * (imb_ratio**(cls_idx / (cls_num - 1.0))), 1)
                img_num_per_cls.append(int(num))
        elif imb_type == 'step':
            for cls_idx in range(cls_num // 2):
                img_num_per_cls.append(int(img_max))
            for cls_idx in range(cls_num // 2):
                img_num_per_cls.append(int(img_max * imb_ratio))
        else:
            img_num_per_cls.extend([int(img_max)] * cls_num)
            
        # print(img_num_per_cls)
        # Initialize an empty list, and assign img_num to the corresponding label, E.g. [4, 1, 7]    
        img_num_per_cls_reassigned = [0 for i in range(cls_num)]
        
        for i in range(cls_num):
            label_idx, _ = label_count[i]
            img_num_per_cls_reassigned[label_idx] = img_num_per_cls[i]
            # print("label : {}, orin_label_count : {}, now_label_count : {}".format(i, label_count[i], img_num_per_cls[i]))
        
        # print(img_num_per_cls_reassigned)
        # 5. Drafting designated number of samples from each classes of the original dataset 
        
        num_per_cls_dict = dict()  
        select_idx = []
        
        for the_class, the_img_num in zip(classes, img_num_per_cls_reassigned):
            num_per_cls_dict[the_class] = the_img_num
            idx = np.where(labels_np == the_class)[0]
            np.random.shuffle(idx)
            select_idx.extend(idx[:the_img_num])
            
        train_new = []
        for idx in range(len(train)):
            item = train[idx]
            if idx not in select_idx:
                continue
            train_new.append(item)
        print(len(train_new),"after number")
        self.img_num_per_cls_reassigned = img_num_per_cls_reassigned
        return train_new, self.get_class_probs(img_num_per_cls_reassigned, args.diri)
  

    def get_class_probs(self, img_num_per_cls_reassigned, dirichlet=0.7):
        """
        根据每类样本数量生成类别采样概率张量
        
        Args:
            img_num_per_cls_reassigned: list或1D tensor, 长度C，每个元素表示该类样本数
            THRE: float, 尾部类总概率
        
        Returns:
            BB: torch.tensor, 长度C，每个位置是该类的采样概率
        """
        img_num_per_cls_reassigned = torch.tensor(img_num_per_cls_reassigned, dtype=torch.float32)
        C = len(img_num_per_cls_reassigned)
        
        # 排序获取后80%的类
        sorted_counts, sorted_indices = torch.sort(img_num_per_cls_reassigned)
        cutoff_idx = int(C * 0.2)  # 前20%是头部类
        tail_indices = sorted_indices[cutoff_idx:]  # 后80%是尾部类
        head_indices = sorted_indices[:cutoff_idx]  # 前20%是头部类
        
        BB = torch.zeros(C, dtype=torch.float32)
        
        num_tail = len(tail_indices)
        num_head = len(head_indices)
        
        if num_tail > 0:
            BB[tail_indices] = dirichlet / num_tail
        if num_head > 0:
            BB[head_indices] = (1 - dirichlet) / num_head
        
        return BB
        

    @property
    def train_x(self):
        return self._train_x

    @property
    def train_u(self):
        return self._train_u

    @property
    def val(self):
        return self._val

    @property
    def test(self):
        return self._test

    @property
    def lab2cname(self):
        return self._lab2cname

    @property
    def classnames(self):
        return self._classnames

    @property
    def num_classes(self):
        return self._num_classes

    def get_num_classes(self, data_source):
        """Count number of classes.

        Args:
            data_source (list): a list of Datum objects.
        """
        label_set = set()
        for item in data_source:
            label_set.add(item.label)
        return max(label_set) + 1

    def get_lab2cname(self, data_source):
        """Get a label-to-classname mapping (dict).

        Args:
            data_source (list): a list of Datum objects.
        """
        container = set()
        for item in data_source:
            container.add((item.label, item.classname))
        mapping = {label: classname for label, classname in container}
        labels = list(mapping.keys())
        labels.sort()
        classnames = [mapping[label] for label in labels]
        return mapping, classnames

    def check_input_domains(self, source_domains, target_domains):
        self.is_input_domain_valid(source_domains)
        self.is_input_domain_valid(target_domains)

    def is_input_domain_valid(self, input_domains):
        for domain in input_domains:
            if domain not in self.domains:
                raise ValueError(
                    'Input domain must belong to {}, '
                    'but got [{}]'.format(self.domains, domain)
                )

    def download_data(self, url, dst, from_gdrive=True):
        if not osp.exists(osp.dirname(dst)):
            os.makedirs(osp.dirname(dst))

        if from_gdrive:
            gdown.download(url, dst, quiet=False)
        else:
            raise NotImplementedError

        print('Extracting file ...')

        try:
            tar = tarfile.open(dst)
            tar.extractall(path=osp.dirname(dst))
            tar.close()
        except:
            zip_ref = zipfile.ZipFile(dst, 'r')
            zip_ref.extractall(osp.dirname(dst))
            zip_ref.close()

        print('File extracted to {}'.format(osp.dirname(dst)))


    def split_dataset_by_label(self, data_source):
        """Split a dataset, i.e. a list of Datum objects,
        into class-specific groups stored in a dictionary.

        Args:
            data_source (list): a list of Datum objects.
        """
        output = defaultdict(list)

        for item in data_source:
            output[item.label].append(item)

        return output

    def split_dataset_by_domain(self, data_source):
        """Split a dataset, i.e. a list of Datum objects,
        into domain-specific groups stored in a dictionary.

        Args:
            data_source (list): a list of Datum objects.
        """
        output = defaultdict(list)

        for item in data_source:
            output[item.domain].append(item)

        return output


class DatasetWrapper(TorchDataset):
    def __init__(self, data_source, input_size, transform=None, is_train=False,
                 return_img0=False, k_tfm=1):
        self.data_source = data_source
        self.transform = transform # accept list (tuple) as input
        self.is_train = is_train
        # Augmenting an image K>1 times is only allowed during training
        self.k_tfm = k_tfm if is_train else 1
        self.return_img0 = return_img0

        if self.k_tfm > 1 and transform is None:
            raise ValueError(
                'Cannot augment the image {} times '
                'because transform is None'.format(self.k_tfm)
            )

        # Build transform that doesn't apply any data augmentation
        interp_mode = T.InterpolationMode.BICUBIC
        to_tensor = []
        to_tensor += [T.Resize(input_size, interpolation=interp_mode)]
        to_tensor += [T.ToTensor()]
        normalize = T.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)
        )
        to_tensor += [normalize]
        self.to_tensor = T.Compose(to_tensor)

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        item = self.data_source[idx]

        output = {
            'label': item.label,
            'domain': item.domain,
            'impath': item.impath
        }

        img0 = read_image(item.impath)

        if self.transform is not None:
            if isinstance(self.transform, (list, tuple)):
                for i, tfm in enumerate(self.transform):
                    img = self._transform_image(tfm, img0)
                    keyname = 'img'
                    if (i + 1) > 1:
                        keyname += str(i + 1)
                    output[keyname] = img
            else:
                img = self._transform_image(self.transform, img0)
                output['img'] = img

        if self.return_img0:
            output['img0'] = self.to_tensor(img0)

        return output['img'], output['label']

    def _transform_image(self, tfm, img0):
        img_list = []

        for k in range(self.k_tfm):
            img_list.append(tfm(img0))

        img = img_list
        if len(img) == 1:
            img = img[0]

        return img




import torch
from torch.utils.data import Sampler
import random
from collections import defaultdict
import pdb
class ClassProbSampler(Sampler):
    def __init__(self, data_source, class_probs):
        self.data_source = data_source
        self.class_probs = torch.tensor(class_probs, dtype=torch.float32)
        self.class_probs /= self.class_probs.sum()  # 确保概率和为1
        pdb.set_trace()
        # 获取每个样本的标签
        if hasattr(data_source, 'targets'):
            self.labels = data_source.targets
        elif hasattr(data_source, 'labels'):
            self.labels = data_source.labels
        else:
            raise ValueError("dataset must have 'targets' or 'labels' attribute")
        
        # 按类别记录样本索引
        self.class_indices = defaultdict(list)
        for idx, label in enumerate(self.labels):
            self.class_indices[label].append(idx)
        
        # 每个类都打乱索引
        for k in self.class_indices:
            random.shuffle(self.class_indices[k])
        
        # 记录已用完的类索引
        self.remaining_class_indices = {k: list(v) for k, v in self.class_indices.items()}
        self.total_samples = len(self.labels)
    
    def __iter__(self):
        sampled = set()
        while len(sampled) < self.total_samples:
            cls = int(torch.multinomial(self.class_probs, 1).item())
            
            if self.remaining_class_indices.get(cls):
                idx = self.remaining_class_indices[cls].pop()
            else:
                available_classes = [k for k, v in self.remaining_class_indices.items() if v]
                cls = random.choice(available_classes)
                idx = self.remaining_class_indices[cls].pop()
            
            sampled.add(idx)
            yield idx
    
    def __len__(self):
        return self.total_samples




def build_data_loader(
    data_source=None,
    batch_size=64,
    input_size=224,
    tfm=None,
    is_train=True,
    shuffle=False,
    dataset_wrapper=None, 
    args=None, 
    class_probs=None
):
 
    if args.altersample:
        print("*******************************HERE WE ALTER THE SAMPING MECHANISM*******************************")
        assert class_probs is not None
        
        if dataset_wrapper is None:
            dataset_wrapper = DatasetWrapperer
        data_loader = torch.utils.data.DataLoader(
            dataset_wrapper(data_source, input_size=input_size, transform=tfm, is_train=is_train, class_probs=class_probs),
            batch_size=batch_size,
            num_workers=8,
            shuffle=shuffle,
            drop_last=False,
            pin_memory=False
        )
    else:
        if dataset_wrapper is None:
            dataset_wrapper = DatasetWrapper
        
        # Build data loader
        data_loader = torch.utils.data.DataLoader(
            dataset_wrapper(data_source, input_size=input_size, transform=tfm, is_train=is_train),
            batch_size=batch_size,
            num_workers=8,
            shuffle=shuffle,
            drop_last=False,
            pin_memory=False
        )
        assert len(data_loader) > 0

    return data_loader



import torch
import random
from torch.utils.data import Dataset as TorchDataset
from collections import defaultdict

class DatasetWrapperer(TorchDataset):
    def __init__(self, data_source, input_size, transform=None, is_train=False,
                 return_img0=False, k_tfm=1, class_probs=None):
        self.data_source = data_source
        self.transform = transform
        self.is_train = is_train
        self.k_tfm = k_tfm if is_train else 1
        self.return_img0 = return_img0
        self.class_probs = torch.tensor(class_probs, dtype=torch.float32) if class_probs is not None else None

        if self.k_tfm > 1 and transform is None:
            raise ValueError(
                'Cannot augment the image {} times because transform is None'.format(self.k_tfm)
            )

        # Build default transform
        import torchvision.transforms as T
        interp_mode = T.InterpolationMode.BICUBIC
        to_tensor = [T.Resize(input_size, interpolation=interp_mode), T.ToTensor(),
                     T.Normalize(mean=(0.48145466,0.4578275,0.40821073),
                                 std=(0.26862954,0.26130258,0.27577711))]
        self.to_tensor = T.Compose(to_tensor)

        # 如果提供 class_probs，则初始化索引字典
        if self.class_probs is not None:
            self.labels = [item.label for item in data_source]
            self.class_indices = defaultdict(list)
            for idx, label in enumerate(self.labels):
                self.class_indices[label].append(idx)
            # 打乱每个类的索引
            for k in self.class_indices:
                random.shuffle(self.class_indices[k])
            # 剩余索引
            self.remaining_class_indices = {k: list(v) for k, v in self.class_indices.items()}
            self.total_samples = len(self.labels)
            self.sampled_count = 0

    def __len__(self):
        return self.total_samples if self.class_probs is not None else len(self.data_source)

    def __getitem__(self, idx=None):
        """
        idx参数不再必须，如果提供class_probs则忽略idx，按概率采样
        """
        if self.class_probs is not None and self.is_train:
            # 采样一个类别
            cls = int(torch.multinomial(self.class_probs, 1).item())
            if self.remaining_class_indices.get(cls):
                idx = self.remaining_class_indices[cls].pop()
            else:
                # 该类用完，从其他有剩余的类随机选
                available_classes = [k for k, v in self.remaining_class_indices.items() if v]
                cls = random.choice(available_classes)
                idx = self.remaining_class_indices[cls].pop()

            self.sampled_count += 1
            if self.sampled_count >= self.total_samples:
                # 重置剩余索引，保证下一轮采样可用
                self.remaining_class_indices = {k: list(v) for k, v in self.class_indices.items()}
                for k in self.remaining_class_indices:
                    random.shuffle(self.remaining_class_indices[k])
                self.sampled_count = 0
        else:
            # 普通按索引获取
            if idx is None:
                raise ValueError("idx must be provided if class_probs is None or not training")
            idx = idx

        item = self.data_source[idx]
        output = {'label': item.label, 'domain': item.domain, 'impath': item.impath}
        img0 = read_image(item.impath)

        if self.transform is not None:
            if isinstance(self.transform, (list, tuple)):
                for i, tfm in enumerate(self.transform):
                    img = self._transform_image(tfm, img0)
                    keyname = 'img' if i==0 else f'img{i+1}'
                    output[keyname] = img
            else:
                img = self._transform_image(self.transform, img0)
                output['img'] = img

        if self.return_img0:
            output['img0'] = self.to_tensor(img0)

        return output['img'], output['label']

    def _transform_image(self, tfm, img0):
        img_list = [tfm(img0) for _ in range(self.k_tfm)]
        return img_list[0] if len(img_list)==1 else img_list


def get_preaugment():
    return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
        ])


def augmix(image, preprocess, aug_list, severity=1):
    preaugment = get_preaugment()
    x_orig = preaugment(image)
    x_processed = preprocess(x_orig)
    if len(aug_list) == 0:
        return x_processed
    w = np.float32(np.random.dirichlet([1.0, 1.0, 1.0]))
    m = np.float32(np.random.beta(1.0, 1.0))

    mix = torch.zeros_like(x_processed)
    for i in range(3):
        x_aug = x_orig.copy()
        for _ in range(np.random.randint(1, 4)):
            x_aug = np.random.choice(aug_list)(x_aug, severity)
        mix += w[i] * preprocess(x_aug)
    mix = m * x_processed + (1 - m) * mix
    return mix


class AugMixAugmenter(object):
    def __init__(self, base_transform, preprocess, n_views=2, augmix=False, 
                    severity=1):
        self.base_transform = base_transform
        self.preprocess = preprocess
        self.n_views = n_views
        if augmix:
            self.aug_list = augmentations
        else:
            self.aug_list = []
        self.severity = severity
        
    def __call__(self, x):
        image = self.preprocess(self.base_transform(x))
        views = [augmix(x, self.preprocess, self.aug_list, self.severity) for _ in range(self.n_views)]

        return [image] + views