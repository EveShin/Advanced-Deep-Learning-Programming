import os.path
import cv2
import fcn_network as fn
import torch
import numpy as np

VOC_COLORMAP = [[0, 0, 0], [0, 0, 128], [0, 128, 0], [0, 128, 128], [128, 0, 0], [128, 0, 128],
                [128, 128, 0], [128, 128, 128], [0, 0, 64], [0, 0, 192], [0, 128, 64], [0, 128, 192],
                [128, 0, 64], [128, 0, 192], [128, 128, 64], [128, 128, 192], [0, 64, 0], [0, 64, 128],
                [0, 192, 0], [0, 192, 128], [128, 64, 0]]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)

# ----- 사용자 선택 변수 -----
MODEL_TYPE = "FCN_32S"  # "FCN_32S" 또는 "FCN_8S" 선택

# user parameter
batch_size = 8  # 16이 좋음
num_training = 300000
learning_rate = 0.01
model_save_path = './model/'
image_save_path = './seg_img/'
brestore = False
restore_iter = 0

if not brestore:
    restore_iter = 0

# data load
path = 'C:\\Users\\shina\\Desktop\\dp\\project 3/train'
print('load zip...')
train_img, train_gt = fn.load_semantic_seg_data(path + 'train/train_img/', path + 'train/train_gt/', size=256)
test_img, test_gt = fn.load_semantic_seg_data(path + 'train/train_img/', path + 'train/train_gt/', size=256)
print('load image finish')

# build network (pytorch)
if MODEL_TYPE == "FCN_32S":
    model = fn.FCN_32S().to(DEVICE)
else:
    model = fn.FCN_8S().to(DEVICE)

if brestore:
    print('Model restored from file')
    model.load_state_dict(torch.load(model_save_path + 'model_%d.pt' % restore_iter))
    model.eval()

optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=5e-4, momentum=0.9)

# training Network
for it in range(restore_iter, num_training + 1):
    if it > 100000 and it < 200000:
        optimizer.param_groups[0]['lr'] = 0.001
    if it >= 200000 and it < 300000:
        optimizer.param_groups[0]['lr'] = 0.0001

    batch_img, batch_cls = fn.Mini_batch_training_Seg(train_img, train_gt, batch_size)
    batch_img = np.transpose(batch_img, (0, 3, 1, 2))

    model.train()
    optimizer.zero_grad()
    pred = model(torch.from_numpy(batch_img.astype(np.float32)).to(DEVICE))
    gt_tensor = torch.tensor(batch_cls, dtype=torch.long).to(DEVICE)

    # [B, H, W, 1] -> [B, 1, H, W] -> [B, H, W]로 변형하여 CrossEntropy에 입력
    gt_tensor = torch.permute(gt_tensor, (0, 3, 1, 2)).squeeze(1)

    train_loss = torch.nn.functional.cross_entropy(pred, gt_tensor)
    train_loss.backward()
    optimizer.step()

    if it % 1 == 0:
        print("it: %d   train loss: %f" % (it, train_loss.item()))  # item : pytorch에서 값을 볼때 씀

    if it % 10 == 0 and it != 0:  # 모델 저장 간격 조정
        print('Saving model...')
        if not os.path.isdir(model_save_path):
            os.makedirs(model_save_path)
        torch.save(model.state_dict(), model_save_path + 'model_%d.pt' % it)
        print('Saving model finished.')

    # save result image (세그멘테이션 결과 이미지화하여 저장)
    if it % 10 == 0:
        model.eval()
        for itest in range(10):  # 100개에서 10개로 예시 축소
            img_raw = test_img[itest:itest + 1, :, :, :].astype(np.float32)
            img_scaled = (img_raw / 255.0) * 2 - 1
            img_input = np.transpose(img_scaled, (0, 3, 1, 2))

            with torch.no_grad():
                pred = model(torch.from_numpy(img_input).to(DEVICE))

            pred = pred.cpu().numpy()
            pred = np.argmax(pred[0, :, :, :], axis=0)  # 각 픽셀별 가장 확률 높은 클래스 선택

            test_save = np.zeros(shape=(256, 256, 3), dtype=np.uint8)
            for ic in range(len(VOC_COLORMAP)):
                code = VOC_COLORMAP[ic]
                test_save[np.where(pred == ic)] = code  # 클래스 인덱스에 맞는 컬러 맵핑

            temp = image_save_path + '%d/' % it
            if not os.path.isdir(temp):
                os.makedirs(temp)
            cv2.imwrite(temp + '%d.png' % (itest), test_save)