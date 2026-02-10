import numpy as np
import cv2 # 이미지를 불러오는 라이브러리

# 가우시안 2D를 만들어보자
# x, y 좌표 필요

def gauss_2d(mu1, mu2, sigma=0.5, num=300): # x의 평균, y의 평균, 표준편차, 만드는 개수
    # 호출할 때 값을 정해주면 그 값이 default 값이 됨, 외부에서 입력하면 변하게 됨 -> sigma=0.5
    x = np.random.normal(mu1, sigma, num) # numpy 랜덤으로 값을 불러오는 함수
    y = np.random.normal(mu2, sigma, num)

    return (x, y)

# 시각화
def visualization(paper, dist, color):
    x = dist[0]
    y = dist[1]

    for it in range(len(x)): # 랜덤으로 샘플링된 것을 원으로 어떤 공간에 찍어줌
        x_p = int(64 * x[it] + 256)
        y_p = int(-64 * y[it] + 256)
        cv2.circle(paper, (x_p, y_p), 2, color=color, thickness=2) # 반지름 2, 색상은 입력으로 받은 값, 두께 2

dist1 = gauss_2d(-1.0, -1.0) # dist1은 x의 평균은 -1, y의 평균은 -1인 값을 랜덤으로 생성
dist2 = gauss_2d(1.0, 1.0) # dist2는 x의 평균은 1, y의 평균은 1인 값을 랜덤으로 생성

paper = np.ones((512, 512, 3), dtype=np.uint8) * 255 # 모두 RGB가 255
# paper : 흰 색 공간
# np.ones : 값이 1으로 이루어진 512 X 512 X 3 array

# 화살표(x축, y축)
paper = cv2.arrowedLine(paper, (0, 256), (512, 256), (0, 0, 0), tipLength= 0.025)
paper = cv2.arrowedLine(paper, (256, 512), (256, 0), (0, 0, 0), tipLength= 0.025)

visualization(paper, dist1, color=(255, 0, 0)) # color(B, G, R) -> 파랑
visualization(paper, dist2, color=(0, 0, 255)) # 빨강
cv2.imshow('dist', paper)
cv2.waitKey(-1)