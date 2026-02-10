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
        cls[it] = int(lines[it][:-1]) -1 # 1 - 200 txt file -> 0 - 199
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

        batch_img[it, :, :] = (img_temp / 255.0) * 2 - 1 # image 0 ~ 255 -> 0 ~ 1 -> 0 ~ 2 -> -1 ~ 1
        batch_cls[it] = train_cls[temp]

    return batch_img, batch_cls

class AlexNet(torch.nn.Module):
    def __init__(self, class_num = 200):
        super(AlexNet, self).__init__()

        self.convs = torch.nn.Sequential(
            torch.nn.Conv2d(3, 96, kernel_size=11, stride=4),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=3, stride=2),

            torch.nn.Conv2d(96, 256, kernel_size=5, padding=2, stride=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=3, stride=2),

            torch.nn.Conv2d(256, 384, kernel_size=3, padding=1, stride=1),
            torch.nn.ReLU(),

            torch.nn.Conv2d(384, 384, kernel_size=3, padding=1, stride=1),
            torch.nn.ReLU(),

            torch.nn.Conv2d(384, 256, kernel_size=3, padding=1, stride=1),
            torch.nn.ReLU()

        )

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(7 * 7 * 128, 4096),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(4096, 4096),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(4096, class_num)
        )

    def forward(self, x):
        x = self.covs(x)
        x = torch.reshape(x, [-1, 7 * 7 * 128])
        x = self.mlp(x)

        return x  # output