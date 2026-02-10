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


class ResBlock_Bottle(torch.nn.Module):
    def __init__(self, c_in, c_mid, c_out, bdown=False):
        super(ResBlock_Bottle, self).__init__()
        self.bdown = bdown
        self.c_in = c_in
        self.c_out = c_out
        self.act = torch.nn.ReLU()

        self.bn1 = torch.nn.BatchNorm2d(c_in)
        if bdown:
            self.conv1 = torch.nn.Conv2d(c_in, c_mid, kernel_size=1, stride=2)
            self.avgp = torch.nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            self.conv1 = torch.nn.Conv2d(c_in, c_mid, kernel_size=1)

        self.bn2 = torch.nn.BatchNorm2d(c_mid)
        self.conv2 = torch.nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1)

        self.bn3 = torch.nn.BatchNorm2d(c_mid)
        self.conv3 = torch.nn.Conv2d(c_mid, c_out, kernel_size=1)

        self.conv_y = torch.nn.Conv2d(c_in, c_out, kernel_size=1)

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

class ResBlock_Bottle_SE(torch.nn.Module):
    def __init__(self, c_in, c_out, bdown=False, r=16):
        super(ResBlock_Bottle_SE, self).__init__()
        self.bdown = bdown
        self.c_in = c_in
        self.c_out = c_out
        self.act = torch.nn.ReLU()

        self.bn1 = torch.nn.BatchNorm2d(c_in)
        if bdown:
            self.conv1 = torch.nn.Conv2d(c_in, c_in, kernel_size=1, stride=2)
            self.avgp = torch.nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            self.conv1 = torch.nn.Conv2d(c_in, c_out, kernel_size=1)

        self.bn2 = torch.nn.BatchNorm2d(c_in)
        self.conv2 = torch.nn.Conv2d(c_in, c_in, kernel_size=3, padding=1)

        self.bn3 = torch.nn.BatchNorm2d(c_in)
        self.conv3 = torch.nn.Conv2d(c_in, c_out, kernel_size=1)

        self.conv_y = torch.nn.Conv2d(c_in, c_out, kernel_size=1)

        # -------------------------------------
        # 여기에 SE 어텐션이 들어가야 함

        self.SE_module = torch.nn.Sequential(
            torch.nn.Linear(c_out, c_out // r),
            torch.nn.ReLU(),
            torch.nn.Linear(c_out // r, c_out),
            torch.nn.Sigmoid()
        )

        # -------------------------------------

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

        # --------------------------------------
        # SE 어텐션
        # x = [B, c_out, H, W] -> x_p = [B, c_out]
        x_se = torch.mean(x, dim=(2,3)) # x_se = [B, c_out]
        x_se = self.SE_module(x_se) # x_se = [B, c_out] -> x_se = [B, c_out, 1, 1]
        # x_se = torch.reshape(x_se, [-1, self.c_out, 1, 1])
        x_se = x_se.unsqueeze(2)
        x_se = x_se.unsqueeze(3)
        x = x * x_se
        # --------------------------------------

        if self.bdown:
            y = self.avgp(y)

        y = self.conv_y(y)

        x = x + y  # shape (B, c_out, H/2, W/2)

        return x
class ResNet50_SE(torch.nn.Module):
    def __init__(self, class_num=200):
        super(ResNet50_SE, self).__init__()
        # original image (B, 3, 128, 128)
        self.conv_img = torch.nn.Conv2d(3, 64, kernel_size=7, padding=3, stride=2)

        self.maxp = torch.nn.MaxPool2d(3, stride=2, padding=1)

        self.block2_x = torch.nn.Sequential(ResBlock_Bottle_SE(64, 256),
                                            ResBlock_Bottle_SE(64, 256),
                                            ResBlock_Bottle_SE(64, 256),
                                            )

        self.block3_x = torch.nn.Sequential(ResBlock_Bottle_SE(128, 512, bdown=True),
                                            ResBlock_Bottle_SE(128, 512),
                                            ResBlock_Bottle_SE(128, 512),
                                            ResBlock_Bottle_SE(128, 512),
                                            )

        self.block4_x = torch.nn.Sequential(ResBlock_Bottle_SE(256, 1024, bdown=True),
                                            ResBlock_Bottle_SE(256, 1024),
                                            ResBlock_Bottle_SE(256, 1024),
                                            ResBlock_Bottle_SE(256, 1024),
                                            ResBlock_Bottle_SE(256, 1024),
                                            ResBlock_Bottle_SE(256, 1024),
                                            )

        self.block5_x = torch.nn.Sequential(ResBlock_Bottle_SE(512, 2048, bdown=True),
                                            ResBlock_Bottle_SE(512, 2048),
                                            ResBlock_Bottle_SE(512, 2048),
                                            )

        self.bn = torch.nn.BatchNorm2d(2048)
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


'''
Bam attention

self.ch_atten = torch.nn.Sequential(
torch.nn.Linear(c_out, c_out // r),
torch.nn.ReLU(),
torch.nn.Linear(c_out // r, c_out),
torch.nn.Sigmoid()
)

self.sp_atten = torch.nn.Sequential(
    torch.nn.Conv2d(c_out, c_out // r, kernel_size=1),
    torch.nn.ReLU(),
    torch.nn.Conv2d(c_out // r, c_out // r, kernel_size=3, dilation=4, padding=4),
    torch.nn.ReLU(),
    torch.nn.Conv2d(c_out // r, c_out // r, kernel_size=3, dilation=4, padding=4),
    torch.nn.ReLU(),
    torch.nn.Conv2d(c_out // r, c_out // r, kernel_size=1),
)
'''
'''
# x = [B, c_out, H, W]
x_ch = torch.mean(x, dim=(2,3))
x_ch = self.ch_atten(x_ch)
x_sp = self.sp_atten(x)
x_ch = torch.reshape(x_ch, [-1, self.c_out, 1, 1)
x = x + x * torch.sigmoid(x_sp + x_ch)
'''


'''
# CBAM attention
# x = [B, c_out, H, W]

x_ch_avg = torch.mean(x, dim =(2, 3))
x_ch_max, _ = torch.max(x, dim = 2)
x_ch_max, _ = torch.max(x_ch_max, dim = 2)
x_ch_avg = self.ch_atten(x_ch_avg)
x_ch_max, _ = self.ch_atten(x_ch_max)
x_ch_at = torch.sigmoid(x_ch_avg + x_ch_max)

x_ch = self.ch_atten(x_ch)
x_sp = self.sp_atten(x)
x_ch = torch.reshape(x_ch, [-1, self.c_out, 1, 1])
x = x + x * torch.sigmoid(x_sp + x_ch)
'''


'''
# CBAM Spatial

self.ch_attn = torch.nn.Sequential(
    torch.nn.Linear(c_out, c_out // r),
    torch.nn.ReLU(),
    torch.nn.Linear(c_out // r, c_out),
)

self.sp_atten = torch.nn.Sequential(
    torch.nn.Conv2d(2, 1, kernel_size=7, padding=3),
    torch.nn.Sigmoid()
)
'''

'''
# CBAM Spatial
# x = [B, c_out, H, W]

x_ch_avg = torch.mean(x, dim =(2, 3))
x_ch_max, _ = torch.max(x, dim = 2)
x_ch_max, _ = torch.max(x_ch_max, dim = 2)
x_ch_avg = self.ch_atten(x_ch_avg)
x_ch_max, _ = self.ch_atten(x_ch_max)
x_ch_at = torch.sigmoid(x_ch_avg + x_ch_max)
x_ch_at = torch.reshape(x_ch_at, [-1, self.c_out, 1, 1])

x_cbam= x * x_ch_at

x_sp_avg = torch.mean(x, dim = 1, keepdim=True)
x_sp_max, _ = torch.max(x, dim = 1, keepdim=True)
x_sp = torch.cat([x_sp_avg, x_sp_max], dim=1)
x_sp_at = self.sp_atten(x_sp)

x = x_cbam * x_sp_at + x # 자유

'''
