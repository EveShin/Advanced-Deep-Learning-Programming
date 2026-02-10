import torch
import numpy as np
import cv2
import os

# ---------------------------------------------------------
# [공통 유틸리티 함수] 원본 주석 및 코드 보존
# ---------------------------------------------------------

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
        img_temp = cv2.imdecode(np.frombuffer(imp_temp, np.uint8), 1)
        img_temp = img_temp.astype(np.float32)

        batch_img[it, :, :] = (img_temp / 255.0) * 2 - 1  # image 0 ~ 255 -> 0 ~ 1 -> 0 ~ 2 -> -1 ~ 1
        batch_cls[it] = train_cls[temp]

    return batch_img, batch_cls

# ---------------------------------------------------------
# [ResNet 블록 정의] 원본 주석 및 코드 보존
# ---------------------------------------------------------

# 기본 ResBlock (ResNet18용)
class ResBlock(torch.nn.Module):
    def __init__(self, c_in, c_out, k_size=3, p_size=1, bdown=False):
        super(ResBlock, self).__init__()
        self.bdown = bdown
        self.c_in = c_in
        self.c_out = c_out

        if bdown:
            self.conv1 = torch.nn.Conv2d(c_in, c_out, kernel_size=k_size, padding=p_size, stride=2)
            self.avgp = torch.nn.AvgPool2d(kernel_size=2, padding=2)
        else:
            self.conv1 = torch.nn.Conv2d(c_in, c_out, kernel_size=k_size, padding=p_size)

        if c_in != c_out:
            self.conv1x1 = torch.nn.Conv2d(c_in, c_out, kernel_size=1)

        self.bn1 = torch.nn.BatchNorm2d(c_out)
        self.act = torch.nn.ReLU()

        self.conv2 = torch.nn.Conv2d(c_out, c_out, kernel_size=k_size, padding=p_size)
        self.bn2 = torch.nn.BatchNorm2d(c_out)

    def forward(self, x):
        y = x # input feature (B, 64, H, W)
        x = self.conv1(x) # (B, 128, H/2, W/2)
        x = self.bn1(x) # (B, 128, H/2, W/2)
        x = self.act(x) # (B, 128, H/2, W/2)

        x = self.conv2(x) # (B, 128, H/2, W/2)
        x = self.bn2(x) # (B, 128, H/2, W/2)

        if self.bdown:
            y = self.avgp(y) # (B, 128, H/2, W/2) # input feature shape (B, 64, H/2, W/2)

        if self.c_in != self.c_out:
            y = self.conv1x1(y) # input feature shape (B, c_out, H/2, W/2)

        x = x + y
        x = self.act(x)

        return x

# Pre-activation ResBlock (function_pre.py용)
class ResBlock_Pre(torch.nn.Module):
    def __init__(self, c_in, c_out, k_size=3, p_size=1, bdown=False):
        super(ResBlock_Pre, self).__init__()
        self.bdown = bdown
        self.c_in = c_in
        self.c_out = c_out

        if bdown:
            self.conv1 = torch.nn.Conv2d(c_in, c_out, kernel_size=k_size, padding=p_size, stride=2)
            self.avgp = torch.nn.AvgPool2d(kernel_size=2, padding=2)
        else:
            self.conv1 = torch.nn.Conv2d(c_in, c_out, kernel_size=k_size, padding=p_size)

        if c_in != c_out:
            self.conv1x1 = torch.nn.Conv2d(c_in, c_out, kernel_size=1)

        self.bn1 = torch.nn.BatchNorm2d(c_in)
        self.act = torch.nn.ReLU()

        self.conv2 = torch.nn.Conv2d(c_out, c_out, kernel_size=k_size, padding=p_size)
        self.bn2 = torch.nn.BatchNorm2d(c_out)

    def forward(self, x):
        y = x  # input feature (B, c_in, H, W)
        x = self.bn1(x)  # (B, c_in, H/2, W/2)
        x = self.act(x)  # (B, c_in, H/2, W/2)
        x = self.conv1(x)  # (B, c_out, H/2, W/2)

        x = self.bn2(x)  # (B, c_out, H/2, W/2)
        x = self.act(x)  # (B, c_out, H/2, W/2)
        x = self.conv2(x)  # (B, c_out, H/2, W/2)

        if self.bdown:
            y = self.avgp(y)  # (B, 128, H/2, W/2) # input feature shape (B, c_in, H/2, W/2)

        if self.c_in != self.c_out:
            y = self.conv1x1(y)  # input feature shape (B, c_out, H/2, W/2)

        x = x + y # shape (B, c_out, H/2, W/2)

        return x

# Bottleneck ResBlock (ResNet50용)
class ResBlock_Bottle(torch.nn.Module):
    def __init__(self, c_in, c_out, bdown=False):
        super(ResBlock_Bottle, self).__init__()
        self.bdown = bdown
        self.c_in = c_in
        self.c_out = c_out
        self.act = torch.nn.ReLU()

        self.bn1 = torch.nn.BatchNorm2d(c_in)
        if bdown:
            self.conv1 = torch.nn.Conv2d(c_in, c_in, kernel_size=1, stride=2)
            self.avgp = torch.nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            self.conv1 = torch.nn.Conv2d(c_in, c_in, kernel_size=1)

        self.bn2 = torch.nn.BatchNorm2d(c_in)
        self.conv2 = torch.nn.Conv2d(c_in, c_in, kernel_size=3, padding=1)

        self.bn3 = torch.nn.BatchNorm2d(c_in)
        self.conv3 = torch.nn.Conv2d(c_in, c_out, kernel_size=1)

        self.conv_y = torch.nn.Conv2d(c_in, c_in, kernel_size=1)

    def forward(self, x):
        y = x  # input feature (B, c_in, H, W)
        x = self.bn1(x)  # (B, c_in, H, W)
        x = self.act(x)  # (B, c_in, H, W)
        x = self.conv1(x)  # (B, c_in, H, W)

        x = self.bn2(x)  # (B, c_in, H, W)
        x = self.act(x)  # (B, c_in, H, W)
        x = self.conv2(x)  # (B, c_in, H, W)

        x = self.bn3(x)  # (B, c_in, H, W)
        x = self.act(x)  # (B, c_in, H, W)
        x = self.conv3(x)  # (B, c_out, H, W)

        if self.bdown:
            y = self.avgp(y)

        y = self.conv_y(y)

        x = x + y  # shape (B, c_out, H/2, W/2)

        return x

# ---------------------------------------------------------
# [네트워크 모델 정의] 원본 주석 및 코드 보존
# ---------------------------------------------------------

# ResNet18 (기본)
class ResNet18(torch.nn.Module):
    def __init__(self, class_num = 200):
        super(ResNet18, self).__init__()
        # original image (B, 3, 128, 128)
        self.conv_img = torch.nn.Conv2d(3, 64, kernel_size=7, padding=3, stride=2)
        self.bn1 = torch.nn.BatchNorm2d(64)
        self.act = torch.nn.ReLU()

        self.maxp = torch.nn.MaxPool2d(3, stride=2, padding=1)

        self.block1 = ResBlock(64, 64)
        self.block2 = ResBlock(64, 64)

        self.block3 = ResBlock(64, 128, bdown=True)
        self.block4 = ResBlock(128, 128)

        self.block5 = ResBlock(128, 256, bdown=True)
        self.block6 = ResBlock(256, 256)

        self.block7 = ResBlock(256, 512, bdown=True)
        self.block8 = ResBlock(512, 512)

        self.fc = torch.nn.Linear(512, class_num)

    def forward(self, x):
        x = self.conv_img(x) # [B, 64, 64, 64]
        x = self.bn1(x)
        x = self.act(x)
        x = self.maxp(x) # [B, 64, 32, 32]

        x = self.block1(x)
        x = self.block2(x) # [B, 64, 32, 32]

        x = self.block3(x) # [B, 128, 16, 16]
        x = self.block4(x) # [B, 128, 16, 16]

        x = self.block5(x) # [B, 256, 8, 8]
        x = self.block6(x)

        x = self.block7(x) # [B, 512, 4, 4]
        x = self.block8(x)

        x = torch.mean(x, dim = (2, 3)) # [B, C, H, W] # [B, 512]
        x = self.fc(x) # [B, 200]

        return x

# ResNet18 (Pre-activation)
class ResNet18_Pre(torch.nn.Module):
    def __init__(self, class_num=200):
        super(ResNet18_Pre, self).__init__()
        # original image (B, 3, 128, 128)
        self.conv_img = torch.nn.Conv2d(3, 64, kernel_size=7, padding=3, stride=2)

        self.maxp = torch.nn.MaxPool2d(3, stride=2, padding=1)

        self.block1 = ResBlock_Pre(64, 64)
        self.block2 = ResBlock_Pre(64, 64)

        self.block3 = ResBlock_Pre(64, 128, bdown=True)
        self.block4 = ResBlock_Pre(128, 128)

        self.block5 = ResBlock_Pre(128, 256, bdown=True)
        self.block6 = ResBlock_Pre(256, 256)

        self.block7 = ResBlock_Pre(256, 512, bdown=True)
        self.block8 = ResBlock_Pre(512, 512)

        self.bn = torch.nn.BatchNorm2d(512)
        self.act = torch.nn.ReLU()

        self.fc = torch.nn.Linear(512, class_num)

    def forward(self, x):
        x = self.conv_img(x)  # [B, 64, 64, 64]
        x = self.maxp(x)  # [B, 64, 32, 32]

        x = self.block1(x)
        x = self.block2(x)  # [B, 64, 32, 32]

        x = self.block3(x)  # [B, 128, 16, 16]
        x = self.block4(x)  # [B, 128, 16, 16]

        x = self.block5(x)  # [B, 256, 8, 8]
        x = self.block6(x)

        x = self.block7(x)  # [B, 512, 4, 4]
        x = self.block8(x)
        x = self.bn(x)
        x = self.act(x)

        x = torch.mean(x, dim=(2, 3))  # [B, C, H, W] # [B, 512]
        x = self.fc(x)  # [B, 200]

        return x

# ResNet50 (Bottleneck)
class ResNet50(torch.nn.Module):
    def __init__(self, class_num=200):
        super(ResNet50, self).__init__()
        # original image (B, 3, 128, 128)
        self.conv_img = torch.nn.Conv2d(3, 64, kernel_size=7, padding=3, stride=2)

        self.maxp = torch.nn.MaxPool2d(3, stride=2, padding=1)

        self.block2_x = torch.nn.Sequential(ResBlock_Bottle(64, 256),
                                            ResBlock_Bottle(64, 256),
                                            ResBlock_Bottle(64, 256),
                                            )

        self.block3_x = torch.nn.Sequential(ResBlock_Bottle(128, 512, bdown=True),
                                            ResBlock_Bottle(128, 512),
                                            ResBlock_Bottle(128, 512),
                                            ResBlock_Bottle(128, 512),
                                            )

        self.block4_x = torch.nn.Sequential(ResBlock_Bottle(256, 1024, bdown=True),
                                            ResBlock_Bottle(256, 1024),
                                            ResBlock_Bottle(256, 1024),
                                            ResBlock_Bottle(256, 1024),
                                            ResBlock_Bottle(256, 1024),
                                            ResBlock_Bottle(256, 1024),
                                            )

        self.block5_x = torch.nn.Sequential(ResBlock_Bottle(512, 2048, bdown=True),
                                            ResBlock_Bottle(512, 2048),
                                            ResBlock_Bottle(512, 2048),
                                            )

        self.bn = torch.nn.BatchNorm2d(512)
        self.act = torch.nn.ReLU()

        self.fc = torch.nn.Linear(2048, class_num)

    def forward(self, x):
        x = self.conv_img(x)  # [B, 64, 64, 64]
        x = self.maxp(x)  # [B, 64, 32, 32]
        x = self.block2_x(x)
        x = self.block3_x(x)
        x = self.block4_x(x)
        x = self.block5_x(x)

        x = self.bn(x)
        x = self.act(x)

        x = torch.mean(x, dim=(2, 3))  # [B, C, H, W] # [B, 512]
        x = self.fc(x)  # [B, 200]

        return x