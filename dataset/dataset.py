from tqdm import tqdm
import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import cv2 
import torch
import scipy.io


class CustomLoader(Dataset):
    def transform_labels(self, dataframe, dictionary_classes, onlyresin):
        X = []
        y = []
        for i in range(len(dataframe)):
            if onlyresin == True:
                if (dataframe.loc[i][1] == 1):
                    X.append(dataframe.loc[i][0])
                    y.append(dictionary_classes['resin'])
            else:
                X.append(dataframe.loc[i][0])
                # resin--> Class 1
                if (dataframe.loc[i][1] == 1):
                    y.append(dictionary_classes['resin'])
                # water/agarose --> Class 2
                elif (dataframe.loc[i][2] == 1):
                    y.append(dictionary_classes['water_agarose'])

        return np.array(X), np.array(y)
 
    def __init__(self,csv_file,root_dir,transform=None, subset=False, onlyresin=False):
        self.dictionary={'resin':0, 'water_agarose':1}
        dataframe = pd.read_excel(csv_file)
        self.image_names,self.labels=self.transform_labels(dataframe,self.dictionary, onlyresin)
        self.folder_images = root_dir 
        self.img_height, self.img_width, self.depth = 512, 512, 1

        self.transform = transform
        self.root_dir= root_dir
        self.transform=transform
        self.dataframe=dataframe
        self.image_list=[]
        self.labels_list=[]
        print('Loading images to memory: ')
        if subset:
            self.image_names=self.image_names[:50]
        for position, element in enumerate(tqdm(self.image_names)):
            if '.mat' in element:
                img_path = os.path.join(self.root_dir,'Image',element)
                mask_path = os.path.join(self.root_dir,'Mask',element)
                images = self.load_data(img_path, mask_path)
                if self.transform: 
                    # imgs = [self.transform(torch.from_numpy(np.array(images[image, :, :, 0])).view(1, images[image, :, :, 0].shape[0], images[image, :, :, 0].shape[1])) for image in range(images.shape[0])]
                    # masks = [self.transform(torch.from_numpy(np.array(images[image, :, :, 1])).view(1, images[image, :, :, 1].shape[0], images[image, :, :, 1].shape[1])) for image in range(images.shape[0])]
                    # images = np.concatenate((imgs, masks), axis=-1)
                    images = [
                                (
                                    self.transform(torch.from_numpy(np.array(images[image, :, :, 0])).view(1, images[image, :, :, 0].shape[0], images[image, :, :, 0].shape[1])),  # Imagen transformada
                                    self.transform(torch.from_numpy(np.array(images[image, :, :, 1])).view(1, images[image, :, :, 1].shape[0], images[image, :, :, 1].shape[1]))   # Máscara transformada
                                )
                                for image in range(images.shape[0])
                            ]
                y_label = torch.tensor([self.labels[position]] * len(images))
                self.image_list.extend(images)
                self.labels_list.extend(y_label)
            


    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, item):
        # image = self.transform(self.image_list[item])
        image = self.image_list[item]  
        y_label=self.labels_list[item]

        return image,y_label
    
    def load_data(self, img_path, mask_path):
        images = []
        mask = []

        if '.mat' in img_path:
            img = scipy.io.loadmat(img_path)
            if 'frames_validos' in img:
                img = img["frames_validos"] 
            if 'S' in img:
                img = img["S"]
                img = img['oct'][0,0]
            if 'images' in img:
                img = img['images']

            img = cv2.resize(img, (self.img_height, self.img_width))
            img = img[30:,:,:] # Delete the first rows (black band)
            print()
        if 'mat' in mask_path:
            mask = scipy.io.loadmat(mask_path)
            if 'masks' in mask:
                mask = mask['masks']

            mask = cv2.resize(mask, (self.img_height, self.img_width))
            mask = mask[30:,:,:] # Delete the first rows (black band)

        img = np.moveaxis(img, -1, 0)
        mask = np.moveaxis(mask, -1, 0)
        img = np.expand_dims(img, axis = -1)
        mask = np.expand_dims(mask, axis = -1)  
        imgmask = np.concatenate((img, mask), axis=-1)

        return imgmask
    
