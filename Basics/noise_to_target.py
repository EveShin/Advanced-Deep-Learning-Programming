import torch
import cv2 # used for image processing
import numpy as np # used for array

# 목표 : random noise image -> target image
size = 256
num_of_training = 10000 # 1000 -> 10000
lr = 30 # 0.01 -> 0.5 -> 30

target = cv2.imread('figure.jpg')
target = cv2.resize(target, (size,size)) # 사이즈 조정
cv2.imshow('target', target)
# cv2.waitKey(-1)

# match random noise function size with color image data size
random_tensor = torch.randn((size, size, 3), dtype=torch.float)
# clip function
random_tensor = torch.clip(random_tensor, min=-1.0, max=1.0) # random_tensor = [-1.3, 2.4, 0.7, -0.2] → [-1, 1.0, 0.7, -0.2]

# 이미지 데이터 사이즈와 random_tensor 크기를 같게 변경
#vis_rt = (random_tensor + 1) / 2 * 255.0 # random_tensor -1 ~ 1 -> 0 ~ 2 -> 0 ~ 1 -> 0 ~ 255
#vis_rt = vis_rt.numpy()
#cv2.imshow('rt', vis_rt.astype(np.uint8))

# cv2.waitKey(-1)

# target 크기 조정
target = (target / 255) * 2 - 1 # 0 ~ 255 -> 0 ~ 1 -> 0 ~ 2 -> -1 ~ 1 (random_tensor이랑 정반대)
target = torch.from_numpy(target)

for it in range(num_of_training):
    random_tensor.requires_grad = True
    loss = torch.mean((target - random_tensor) ** 2) # loss가 최소일때 : target = random_tensor
    loss.backward()

    with torch.no_grad(): # 그레디언트 계산 안하겠다 -> 밑에 코드, 업데이트 하는 과정 마저 그레디언트 계산하기 때문에 필요
        random_tensor = random_tensor - lr * random_tensor.grad

    print('it:  %d loss val : %.5f ' %(it, loss))

    vis_rt = (random_tensor + 1) / 2 * 255.0
    vis_rt = vis_rt.numpy()
    cv2.imshow('rt', vis_rt.astype(np.uint8))

    cv2.waitKey(1) # wait 1ms

cv2.waitKey(-1)