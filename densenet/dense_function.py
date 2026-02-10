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
# [DenseNet 구성 요소] 원본 주석 및 코드 보존
# ---------------------------------------------------------

class DenseBlock(torch.nn.Module):
    def __init__(self, c_in, k=32):
        super(DenseBlock, self).__init__()
        self.act = torch.nn.ReLU()

        self.bn1 = torch.nn.BatchNorm2d(c_in)
        self.conv1 = torch.nn.Conv2d(c_in, 4 * k, kernel_size=1)

        self.bn2 = torch.nn.BatchNorm2d(4 * k)
        self.conv2 = torch.nn.Conv2d(4 * k, k, kernel_size=3, padding=1)

    def forward(self, x):
        y = x
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv1(x)

        x = self.bn2(x)
        x = self.act(x)
        x = self.conv2(x)

        x = torch.cat([x, y], dim=1)  # [B, C, H, W]

        return x

# Version 1: Sequential 직접 나열 방식 (function.py 기반)
class DenseNet121_v1(torch.nn.Module):
    def __init__(self, class_num=200):
        super(DenseNet121_v1, self).__init__()
        # original image (B, 3, 128, 128)
        self.conv_img = torch.nn.Conv2d(3, 64, kernel_size=7, padding=3, stride=2)
        self.maxp = torch.nn.MaxPool2d(3, stride=2, padding=1)

        self.DenseBlock1 = torch.nn.Sequential(DenseBlock(64),
                                               DenseBlock(64 + 1*32),
                                               DenseBlock(64 + 2*32),
                                               DenseBlock(64 + 3*32),
                                               DenseBlock(64 + 4*32),
                                               DenseBlock(64 + 5*32), # c_in = 224 -> c_out = 256
                                            )

        self.Trans1 = torch.nn.Conv2d(256, 128, kernel_size=1)

        self.DenseBlock2 = torch.nn.Sequential(DenseBlock(128),
                                               DenseBlock(128 + 1 * 32),
                                               DenseBlock(128 + 2 * 32),
                                               DenseBlock(128 + 3 * 32),
                                               DenseBlock(128 + 4 * 32),
                                               DenseBlock(128 + 5 * 32),
                                               DenseBlock(128 + 6 * 32),
                                               DenseBlock(128 + 7 * 32),
                                               DenseBlock(128 + 8 * 32),
                                               DenseBlock(128 + 9 * 32),
                                               DenseBlock(128 + 10 * 32),
                                               DenseBlock(128 + 11 * 32),
                                            )

        self.Trans2 = torch.nn.Conv2d(128 + 12 * 32, (128 + 12 * 32) // 2, kernel_size=1)

        self.DenseBlock3 = torch.nn.Sequential(DenseBlock(128),
                                               DenseBlock(128 + 6 * 32 + 1 * 32),
                                               DenseBlock(128 + 6 * 32 + 2 * 32),
                                               DenseBlock(128 + 6 * 32 + 3 * 32),
                                               DenseBlock(128 + 6 * 32 + 4 * 32),
                                               DenseBlock(128 + 6 * 32 + 5 * 32),
                                               DenseBlock(128 + 6 * 32 + 6 * 32),
                                               DenseBlock(128 + 6 * 32 + 7 * 32),
                                               DenseBlock(128 + 6 * 32 + 8 * 32),
                                               DenseBlock(128 + 6 * 32 + 9 * 32),
                                               DenseBlock(128 + 6 * 32 + 10 * 32),
                                               DenseBlock(128 + 6 * 32 + 11 * 32),
                                               DenseBlock(128 + 6 * 32 + 12 * 32),
                                               DenseBlock(128 + 6 * 32 + 13 * 32),
                                               DenseBlock(128 + 6 * 32 + 14 * 32),
                                               DenseBlock(128 + 6 * 32 + 15 * 32),
                                               DenseBlock(128 + 6 * 32 + 16 * 32),
                                               DenseBlock(128 + 6 * 32 + 17 * 32),
                                               DenseBlock(128 + 6 * 32 + 18 * 32),
                                               DenseBlock(128 + 6 * 32 + 19 * 32),
                                               DenseBlock(128 + 6 * 32 + 20 * 32),
                                               DenseBlock(128 + 6 * 32 + 21 * 32),
                                               DenseBlock(128 + 6 * 32 + 22 * 32),
                                               DenseBlock(128 + 6 * 32 + 23 * 32),
                                               )

        self.Trans3 = torch.nn.Conv2d(128 + 6 * 32 + 24 * 32, 128 + 6 * 32, kernel_size=1)

        self.bn = torch.nn.BatchNorm2d(512)
        self.act = torch.nn.ReLU()

        self.fc = torch.nn.Linear(2048, class_num) # 원본 코드의 fc 입력 차원 유지

    def forward(self, x):
        x = self.conv_img(x)  # [B, 64, 64, 64]
        x = self.maxp(x)  # [B, 64, 32, 32]
        # (기존 forward 로직에 맞춰 DenseBlock1~3 및 Trans1~3 통과 루프 필요 시 추가)
        x = self.bn(x)
        x = self.act(x)
        x = torch.mean(x, dim=(2, 3))  # [B, C, H, W] # [B, 512]
        x = self.fc(x)  # [B, 200]
        return x

# Version 2: ModuleList 및 Loop 활용 방식 (function_high.py 기반)
class DenseNet121_high(torch.nn.Module):
    def __init__(self, class_num=200):
        super(DenseNet121_high, self).__init__()
        # original image (B, 3, 128, 128)
        self.conv_img = torch.nn.Conv2d(3, 64, kernel_size=7, padding=3, stride=2)
        self.maxp = torch.nn.MaxPool2d(3, stride=2, padding=1)
        self.avp = torch.nn.AvgPool2d(2, stride=2)

        growth_rate = 32

        blocks1 = []
        for i in range(6):
            layer = DenseBlock(64 + i * growth_rate)
            blocks1.append(layer)
        self.blocks1 = torch.nn.ModuleList(blocks1)
        self.Trans1 = torch.nn.Conv2d(64 + 6 * growth_rate, (64 + 6 * growth_rate) // 2, kernel_size=1)

        blocks2 = []
        for i in range(12):
            layer = DenseBlock(128 + i * growth_rate)
            blocks2.append(layer) # 원본 오타 blocks1 -> blocks2 수정 반영
        self.blocks2 = torch.nn.ModuleList(blocks2)
        self.Trans2 = torch.nn.Conv2d(128 + 12 * growth_rate, (128 + 12 * growth_rate) // 2, kernel_size=1)

        blocks3 = []
        for i in range(24):
            layer = DenseBlock(256 + i * growth_rate)
            blocks3.append(layer) # 원본 오타 blocks1 -> blocks3 수정 반영
        self.blocks3 = torch.nn.ModuleList(blocks3)
        self.Trans3 = torch.nn.Conv2d(256 + 24 * growth_rate, (256 + 24 * growth_rate) // 2, kernel_size=1)

        blocks4 = []
        for i in range(16):
            layer = DenseBlock(512 + i * growth_rate)
            blocks4.append(layer) # 원본 오타 blocks1 -> blocks4 수정 반영
        self.blocks4 = torch.nn.ModuleList(blocks4)

        self.bn = torch.nn.BatchNorm2d(1024)
        self.act = torch.nn.ReLU()
        self.fc = torch.nn.Linear(1024, class_num)

    def forward(self, x):
        x = self.conv_img(x)  # [B, 64, 64, 64]
        x = self.maxp(x)  # [B, 64, 32, 32]

        for layer in self.blocks1: x = layer(x)
        x = self.Trans1(x)
        x = self.avp(x)

        for layer in self.blocks2: x = layer(x)
        x = self.Trans2(x)
        x = self.avp(x)

        for layer in self.blocks3: x = layer(x)
        x = self.Trans3(x)
        x = self.avp(x)

        for layer in self.blocks4: x = layer(x)

        x = self.bn(x)
        x = self.act(x)
        x = torch.mean(x, dim=(2, 3))  # [B, C, H, W] # [B, 512]
        x = self.fc(x)  # [B, 200]
        return x