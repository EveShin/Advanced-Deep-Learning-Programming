import torch
import numpy as np
import cv2


# ----- Version 1: Single Layer (mlp1_function.py) -----
class NeuralNet_v1(torch.nn.Module):
    def __init__(self, input_size):
        super(NeuralNet_v1, self).__init__()  # 물려받음
        self.input_size = input_size

        # fully connected layer
        # Linear : x0 * w0, x1 * w1, ... xn * wn
        self.fc1 = torch.nn.Linear(input_size, 1)  # output은 binary 구분(빨강 혹은 파랑) -> 1차원
        self.act = torch.nn.Sigmoid()

    # 핵심(Neural Network)
    def forward(self, x):  # class를 불렀을 때 동작하는 부분
        # self.fc1을 통과
        x = self.fc1(x)  # input : [400, 2] -> [400, 1] 2차원짜리 데이터 400개를 1차원짜리 400개로 만듦
        # 좌표 x1, x2.. x400
        # self.act을 통과
        x = self.act(x)  # sigmoid function을 통과하기 때문에 차원 변화 없음 : [400, 1]

        return x  # output


# ----- Version 2: 2 Layers (mlp2_function.py) -----
class NeuralNet_v2(torch.nn.Module):
    def __init__(self, input_size):
        super(NeuralNet_v2, self).__init__()  # 물려받음
        self.input_size = input_size
        # first layer
        self.fc1 = torch.nn.Linear(input_size, 3)  # output 3차원
        # second layer
        self.fc2 = torch.nn.Linear(3, 1)  # input 3차원 output 1차원
        self.act = torch.nn.Sigmoid()

    # 핵심(Neural Network)
    def forward(self, x):  # class를 불렀을 때 동작하는 부분
        x = self.fc1(x)  # input : [400, 2] -> [400, 3] 2차원짜리 데이터 400개를 3차원짜리 400개로 만듦
        x = self.act(x)  # sigmoid function을 통과하기 때문에 차원 변화 없음 : [400, 3]

        x = self.fc2(x)  # input : [400, 3] -> [400, 1]
        x = self.act(x)  # [400, 1]

        return x  # output


# ----- Version 3: 3 Layers & ReLU (mlp3_function.py) -----
class NeuralNet_v3(torch.nn.Module):
    def __init__(self, input_size):
        super(NeuralNet_v3, self).__init__()  # 물려받음
        self.input_size = input_size
        # first layer
        self.fc1 = torch.nn.Linear(input_size, 4)  # output 4차원
        # second layer
        self.fc2 = torch.nn.Linear(4, 2)  # input 4차원 output 2차원
        self.fc3 = torch.nn.Linear(2, 1)  # input 2차원 output 1차원
        self.act_ReLU = torch.nn.ReLU()
        self.act_sigmoid = torch.nn.Sigmoid()

    # 핵심(Neural Network)
    # x = x - lr * x.grad()
    # gradient가 0에 가깝다는 것은 x가 업데이트가 되지 않는다는 뜻
    # 그래서 sigmoid function이 아닌 relu function을 쓰자

    def forward(self, x):  # class를 불렀을 때 동작하는 부분
        x = self.fc1(x)  # input : [400, 2] -> [400, 4] 2차원짜리 데이터 400개를 3차원짜리 400개로 만듦
        # __init__ 수정해야 ReLU 쓸 수 있음
        x = self.act_ReLU(x)  # sigmoid function을 통과하기 때문에 차원 변화 없음 : [400, 4]

        x = self.fc2(x)  # input : [400, 4] -> [400, 2]
        x = self.act_ReLU(x)  # [400, 2]

        x = self.fc3(x)  # input : [400, 2] -> [400, 1]
        x = self.act_sigmoid(x)  # [400, 1]
        # 마지막에는 sigmoid 이용해야함 => binary classifier

        return x  # output


# ----- 공통 데이터 생성 함수 -----
def train_test_set(mu_x1, mu_y1, mu_x2, mu_y2, mu_x3, mu_y3, mu_x4, mu_y4, sigma=0.5):  # 4개
    # training set / test set
    train = np.zeros((400, 2), dtype=np.float32)  # 400개의 2차원 data : (1, 3), (1, 1), (1.5, 0.1), ... 400개
    # np.zeros : 0으로 꽉찬 array
    test = np.zeros((200, 2), dtype=np.float32)  # (1, 3), (1, 1), (1.5, 0.1), ... 200개

    # gt = ground truth / label : 정답
    train_gt = np.zeros((400, 1), dtype=np.float32)  # binary 분류이므로 1차원
    test_gt = np.zeros((200, 1), dtype=np.float32)

    # ----- training set
    # 100 단위로 끊어서 값을 넣기
    for it in range(400):
        if it < 100:  # 앞에 100개는 distribution 1 값을 저장
            train[it, 0] = np.random.normal(mu_x1, sigma)
            train[it, 1] = np.random.normal(mu_y1, sigma)
            train_gt[it, 0] = 0  # dist1의 정답은 0

        elif it >= 100 and it < 200:
            train[it, 0] = np.random.normal(mu_x2, sigma)
            train[it, 1] = np.random.normal(mu_y2, sigma)
            train_gt[it, 0] = 1  # dist2의 정답은 1

        elif it >= 200 and it < 300:
            train[it, 0] = np.random.normal(mu_x3, sigma)
            train[it, 1] = np.random.normal(mu_y3, sigma)
            train_gt[it, 0] = 1  # dist3의 정답은 1

        else:  # 나머지 100개는 distribution 4 값을 저장
            train[it, 0] = np.random.normal(mu_x4, sigma)
            train[it, 1] = np.random.normal(mu_y4, sigma)
            train_gt[it, 0] = 0  # dist4의 정답은 0

    # ----- test set (생략 없이 동일하게 적용) -----
    for it in range(200):
        if it < 50:
            test[it, 0] = np.random.normal(mu_x1, sigma)
            test[it, 1] = np.random.normal(mu_y1, sigma)
            test_gt[it, 0] = 0
        elif it >= 50 and it < 100:
            test[it, 0] = np.random.normal(mu_x2, sigma)
            test[it, 1] = np.random.normal(mu_y2, sigma)
            test_gt[it, 0] = 1
        elif it >= 100 and it < 150:
            test[it, 0] = np.random.normal(mu_x3, sigma)
            test[it, 1] = np.random.normal(mu_y3, sigma)
            test_gt[it, 0] = 1
        else:
            test[it, 0] = np.random.normal(mu_x4, sigma)
            test[it, 1] = np.random.normal(mu_y4, sigma)
            test_gt[it, 0] = 0

    return train, train_gt, test, test_gt