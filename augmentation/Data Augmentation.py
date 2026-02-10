import cv2

img = cv2.imread('./파일명')
img = cv2.resize(img, (512, 512))
cv2.imshow('ori', img)

# 1. image rotation
h, w, _ = img.shape
M = cv2.getRotationMatrix2D((w / 2, h / 2), 45, 2)
rot_img = cv2.warpAffine(img, M, (w, h))

cv2.imshow('rot', rot_img)

# 2. image flip
flip_img = cv2.flip(img, 1)
cv2.imshow('flip', flip_img)

# 밝기 조절, 노이즈 추가는 MNIST에서는 의미가 없는 증강법
# 즉, 데이터에 맞는 증강 기법을 찾아보자

cv2.waitKey(-1)