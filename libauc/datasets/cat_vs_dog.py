import os
import os.path
import zipfile
import numpy as np
from PIL import Image
from torchvision.datasets.utils import check_integrity, download_url
# reference: https://pytorch.org/vision/0.8/_modules/torchvision/datasets/cifar.html#CIFAR10
# Dataset credit goes to https://www.microsoft.com/en-us/download/details.aspx?id=54765

def _check_integrity(root, train_list, test_list, base_folder):
    for fentry in (train_list + test_list):
        filename, md5 = fentry[0], fentry[1]
        fpath = os.path.join(root, base_folder, filename)
        if not check_integrity(fpath, md5):
          return False
    print('Files already downloaded and verified')
    return True

def load_data(data_path, label_path):
    data = np.load(data_path)
    targets = np.load(label_path)
    return data, targets

def _build_from_zip(root, base_folder, train_list, url, filename):
    download_url(url, root, filename=filename)
    images, labels = [], []
    with zipfile.ZipFile(os.path.join(root, filename)) as zf:
        for name in sorted(zf.namelist()):
            parts = name.split('/')
            if len(parts) != 3 or parts[0] != 'PetImages' or parts[1] not in ('Cat', 'Dog') \
                    or not parts[2].lower().endswith('.jpg'):
                continue
            try:
                with zf.open(name) as f:
                    img = Image.open(f).convert('RGB').resize((32, 32))
            except Exception:  # the archive contains corrupt and empty images
                continue
            images.append(np.asarray(img, dtype=np.uint8))
            labels.append(int(parts[1] == 'Dog'))  # 0 = cat, 1 = dog
    data = np.stack(images)
    targets = np.asarray(labels, dtype=np.int64)
    index = np.random.RandomState(123).permutation(len(data))
    data, targets = data[index], targets[index]
    os.makedirs(os.path.join(root, base_folder), exist_ok=True)
    np.save(os.path.join(root, base_folder, train_list[0][0]), data)
    np.save(os.path.join(root, base_folder, train_list[1][0]), targets)
    print('Built %s: %d images (%d cats, %d dogs)' % (base_folder, len(targets), (targets == 0).sum(), (targets == 1).sum()))

def CAT_VS_DOG(root='./data/', train=True):
    base_folder = "cat_vs_dog"
    url = 'https://download.microsoft.com/download/3/e/1/3e1c3f21-ecdb-4869-8368-6deba77b919f/kagglecatsanddogs_5340.zip'
    filename = "kagglecatsanddogs_5340.zip"
    train_list = [
                  ['cat_vs_dog_data.npy', None],
                  ['cat_vs_dog_label.npy', None],
                  ]
    test_list = []

    # download dataset 
    if not _check_integrity(root, train_list, test_list, base_folder):
       _build_from_zip(root, base_folder, train_list, url, filename)
    
    # train or test set
    if train:
       data_path = os.path.join(root, base_folder, train_list[0][0])
       label_path = os.path.join(root, base_folder, train_list[1][0])
       data, targets = load_data(data_path, label_path) 
       data = data[:-5000]
       targets = targets[:-5000]
    else: 
       data_path = os.path.join(root, base_folder, train_list[0][0])
       label_path = os.path.join(root, base_folder, train_list[1][0])
       data, targets = load_data(data_path, label_path) 
       data = data[-5000:]
       targets = targets[-5000:] 

    return data, targets

if __name__ == '__main__':
    data, targets = CAT_VS_DOG('./data/', train=True)
    print (data.shape, targets.shape)
    data, targets = CAT_VS_DOG('./data/', train=False)
    print (data.shape, targets.shape)
