import torch
import numpy as np
import cv2
import os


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


# Data Augmentation 기능이 포함된 미니 배치 함수
def Mini_batch_training_DA(train_img, train_cls, batch_size):
    # 학습하는데 시간이 좀 더 걸림
    # 테스트할때는 쓰지 않음
    batch_img = np.zeros((batch_size, 28, 28))  # 64, 28, 28, 1 사이즈로 잘 입력 받을 것
    batch_cls = np.zeros(batch_size)

    rand_num = np.random.randint(0, train_img.shape[0], size=batch_size)  # 랜덤으로 batch size 정함

    for it in range(batch_size):
        temp = rand_num[it]

        # Data Augmentation
        x = (train_img[temp, :, :]).astype(np.uint8)  # 특정 이미지 가지고 와서 데이터 타입을 uint8로 변경

        # random flip
        r1 = np.random.randn()  # random 값 받기
        if r1 > 0:  # 0 보다 크면 반전 시켜
            x = cv2.flip(x, 1)

        # random rotation
        r2 = np.random.randn()
        if r2 > 0:
            r_a = np.random.randint(-45, 45)  # user parameter 마음대로 실험적으로 해봐
            h, w = x.shape  # 흑백이므로 채널 제외
            M = cv2.getRotationMatrix2D((w / 2, h / 2), r_a, 1)
            x = cv2.warpAffine(x, M, (w, h))

        # 밝기 조절, 노이즈 추가는 MNIST에서는 의미가 없는 증강법
        # 즉, 데이터에 맞는 증강 기법을 찾아보자

        batch_img[it, :, :] = x.astype(np.float32) / 255.0  # image 0 ~ 255 -> 0 ~ 1 로 scaling
        batch_cls[it] = train_cls[temp]

    return batch_img, batch_cls


# --- NeuralNet (MLP + Dropout 버전) ---
class NeuralNet(torch.nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):  # 입력 받게 수정
        super(NeuralNet, self).__init__()  # 물려받음
        self.input_size = input_size
        self.fc1 = torch.nn.Linear(input_size, hidden_size1)
        self.fc2 = torch.nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = torch.nn.Linear(hidden_size2, output_size)
        self.act_ReLU = torch.nn.ReLU()
        # overfitting 방지
        self.dropout = torch.nn.Dropout(p=0.5)  # p가 커질수록 사용하지않는 노드 수 증가

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_ReLU(x)
        x = self.dropout(x)  # ReLU 뒤에 위치

        x = self.fc2(x)
        x = self.act_ReLU(x)
        x = self.dropout(x)  # ReLU 뒤에 위치

        x = self.fc3(x)

        return x  # output


# --- CNN (기본 버전) ---
class CNN(torch.nn.Module):
    def __init__(self, outputsize=10):  # class 개수 = 10라는 걸 알고있으니 default 값으로 설정
        super(CNN, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 사이즈 감소를 막기 위해 padding 해줌

        self.fc1 = torch.nn.Linear(7 * 7 * 64, 256)  # reshape 이후의 크기
        self.fc2 = torch.nn.Linear(256, 256)
        self.fc3 = torch.nn.Linear(256, 10)

        self.MaxP = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        self.ReLU = torch.nn.ReLU()

    def forward(self, x):
        # x = [B, C, H, W] = [64, 1, 28, 28]
        x = self.conv1(x)  # [64, 32, 28, 28] : input 채널을 1, output 채널을 32로 설정
        x = self.ReLU(x)  # [64, 32, 28, 28] : 활성함수이므로 사이즈 변함 없음
        x = self.MaxP(x)  # [64, 32, 14, 14] : 가로, 세로만 반으로 감소

        x = self.conv2(x)  # [64, 64, 14, 14]
        x = self.ReLU(x)  # [64, 64, 14, 14]
        x = self.MaxP(x)  # [64, 64, 7, 7]

        x = torch.reshape(x, [-1, 7 * 7 * 64])  # [64, 7 * 7 * 64] = fully connected 차원
        x = self.fc1(x)
        x = self.ReLU(x)
        self.dropout = torch.nn.Dropout(p=0.5)  # dropout 추가
        x = self.fc2(x)
        x = self.ReLU(x)
        x = self.fc3(x)
        return x


# --- CNN_v2 (Sequential 고급 버전) ---
class CNN_v2(torch.nn.Module):
    def __init__(self, outputsize=10):
        super(CNN_v2, self).__init__()
        self.convs = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(7 * 7 * 64, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.convs(x)
        x = torch.reshape(x, [-1, 7 * 7 * 64])
        x = self.mlp(x)
        return x