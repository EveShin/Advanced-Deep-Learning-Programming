import torch
import numpy as np
import cv2
import os


# 정답 라벨 읽어서 불러오는 함수
def read_gt(gt_txt, num_img):
    cls = np.zeros(num_img)
    f = open(gt_txt, 'r')
    lines = f.readlines()

    for it in range(len(lines)):
        cls[it] = int(lines[it][:-1]) - 1  # 1 - 200 txt file -> 0 - 199
        # 실제로는 0 - 199 이기 때문
    f.close()

    return cls


# 학습에 이용할 사진을 불러와서 RAM에 쌓기(랜덤 샘플 x)
def load_image(path, num_img):
    # color img 일 경우 : img = np.zeros((num_img, height, width, 3))
    imgs = np.zeros((num_img, 28, 28))  # 흑백 28X28 사진, 뒤에 1(1D) 생략
    cls = np.zeros(num_img)

    cls_names = os.listdir(path)  # 어떤 경로에 있는 폴더 목록을 봄 (train 폴더)
    img_count = 0

    # 사진 불러오기
    for ic in range(len(cls_names)):  # len(cls_name) : 클래스 개수 (0 ~ 9 폴더)
        path_temp = path + cls_names[ic] + '/'
        print(path_temp)
        img_names = os.listdir(path_temp)

        for im in range(len(img_names)):  # 파일 개수
            img = cv2.imread(path_temp + img_names[im])
            # 사진이 잘 불러와지는 지 중간 확인
            # cv2.imshow('1', img)
            # cv2.waitKey(-1)
            imgs[img_count, :, :] = img[:, :, 0]  # 몇 번째 칸에 불러온 사진을 넣어줘라
            cls[img_count] = ic  # 몇번째 칸에 정답을 넣어줘라
            img_count += 1

    return imgs, cls


# zip 파일에 맞춰줌
def Mini_batch_training_zip(z_file, z_file_list, train_cls, batch_size):
    batch_img = np.zeros((batch_size, 128, 128, 3))
    batch_cls = np.zeros(batch_size)

    # train_img  = [20xxxxx, 128, 128, 3]
    rand_num = np.random.randint(0, len(z_file_list), size=batch_size)

    for it in range(batch_size):
        temp = rand_num[it]
        imp_temp = z_file.read(z_file_list[temp])
        img_temp = cv2.imdecode(np.frombuffer(img_temp, np.uint8), 1)
        img_temp = img_temp.astype(np.float32)

        batch_img[it, :, :] = (img_temp / 255.0) * 2 - 1  # image 0 ~ 255 -> 0 ~ 1 -> 0 ~ 2 -> -1 ~ 1
        batch_cls[it] = train_cls[temp]

    return batch_img, batch_cls


class conv_bn_relu(torch.nn.Module):
    def __init__(self, c_in, c_out, k_size = 3, p_size = 1):
        self.convs = torch.nn.Sequential(
            torch.nn.Conv2d(c_in, c_out, kernel_size=k_size, padding=p_size),
            torch.nn.BatchNorm2d(c_out),
            torch.nn.ReLU()
        )

    def foward(self, x):
        x = self.conv_bn_relu(x)
        return x

class VGG16(torch.nn.Module):
    def __init__(self, class_num=200):
        super(VGG16, self).__init__()
        # original image (B, 3, 128, 128)
        self.convs = torch.nn.Sequential(
            conv_bn_relu(3, 64), # (B, 64, 128, 128)
            conv_bn_relu(64, 64), # (B, 64, 128, 128)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 64, 64, 64)

            conv_bn_relu(64, 128), # (B, 128, 64, 64)
            conv_bn_relu(128, 128), # (B, 128, 64, 64)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 128, 32, 32)

            conv_bn_relu(128, 256), # (B, 256, 32, 32)
            conv_bn_relu(256, 256), # (B, 256, 32, 32)
            conv_bn_relu(256, 256), # (B, 256, 32, 32)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 256, 16, 16)

            conv_bn_relu(256, 512), # (B, 512, 16, 16)
            conv_bn_relu(512, 512), # (B, 512, 16, 16)
            conv_bn_relu(512, 512), # (B, 512, 16, 16)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 512, 8, 8)

            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 512, 4, 4)
        )

        self.fcs = torch.nn.Sequential(
            torch.nn.Linear(512 * 4 * 4, 4096),
            torch.nn.BatchNorm1d(4096),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(4096, 4096),
            torch.nn.BatchNorm2d(4096),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(4096, class_num)
        )

    def forward(self, x):
        x = self.covs(x)
        x = torch.reshape(x, [-1, 512 * 4 * 4])
        x = self.fcs(x)

        return x  # output

class VGG19(torch.nn.Module):
    def __init__(self, class_num=200):
        super(VGG19, self).__init__()
        # original image (B, 3, 128, 128)
        self.convs = torch.nn.Sequential(
            conv_bn_relu(3, 64), # (B, 64, 128, 128)
            conv_bn_relu(64, 64), # (B, 64, 128, 128)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 64, 64, 64)

            conv_bn_relu(64, 128), # (B, 128, 64, 64)
            conv_bn_relu(128, 128), # (B, 128, 64, 64)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 128, 32, 32)

            conv_bn_relu(128, 256), # (B, 256, 32, 32)
            conv_bn_relu(256, 256), # (B, 256, 32, 32)
            conv_bn_relu(256, 256), # (B, 256, 32, 32)
            conv_bn_relu(256, 256),  # (B, 256, 32, 32)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 256, 16, 16)

            conv_bn_relu(256, 512), # (B, 512, 16, 16)
            conv_bn_relu(512, 512), # (B, 512, 16, 16)
            conv_bn_relu(512, 512), # (B, 512, 16, 16)
            conv_bn_relu(512, 512),  # (B, 512, 16, 16)
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 512, 8, 8)

            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # (B, 512, 4, 4)
        )

        self.fcs = torch.nn.Sequential(
            torch.nn.Linear(512 * 4 * 4, 4096),
            torch.nn.BatchNorm1d(4096),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(4096, 4096),
            torch.nn.BatchNorm2d(4096),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(4096, class_num)
        )

    def forward(self, x):
        x = self.covs(x)
        x = torch.reshape(x, [-1, 512 * 4 * 4])
        x = self.fcs(x)

        return x  # output