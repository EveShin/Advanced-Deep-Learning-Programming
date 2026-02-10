import mnist_final_utils as fn
import torch
import numpy as np
import os

# user parameter
num_training = 30000  # 10000 -> 100000 -> 30000 모델이 커졌기 때문에 그만큼 늘려줘야 함
learning_rate = 0.1
model_save_path = './model/'  # 모델 저장 경로
brestore = False  # 이어서 학습을 원할때 True로 바꿔주기
restore_iter = 1000  # 이어서 학습 시 불러올 모델 인덱스

# brestore = False일 때 restore_iter 값을 0으로 변경해줘야 처음부터 학습 가능
if not brestore:
    restore_iter = 0

# data load
train_path = './train/'
test_path = './test/'
train_images, train_cls = fn.load_image(train_path, 60000)
test_images, test_cls = fn.load_image(test_path, 10000)

model = fn.CNN_v2()  # CNN_v2 호출

# 모델 불러오기
# 불러온 모델 가중치부터 학습을 시작
if brestore:
    print('Model restored from file')
    model.load_state_dict(torch.load(model_save_path + 'model_%d.pt' % restore_iter))
    model.eval()

optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
loss = torch.nn.CrossEntropyLoss()

# training Network (pytorch)
for it in range(restore_iter, num_training + 1):
    if it > 10000 and it < 20000:
        optimizer.param_groups[0]['lr'] = 0.01
    if it >= 20000 and it < 30000:
        optimizer.param_groups[0]['lr'] = 0.001

    batch_img, batch_cls = fn.Mini_batch_training_DA(train_images, train_cls, 64)
    batch_img = batch_img[:, np.newaxis, :, :]  # [B, C, H, W]로 변경

    model.train()
    optimizer.zero_grad()
    pred = model(torch.from_numpy(batch_img.astype(np.float32)))
    cls_tensor = torch.tensor(batch_cls, dtype=torch.long)

    train_loss = loss(pred, cls_tensor)
    train_loss.backward()
    optimizer.step()

    if it % 100 == 0:
        print("it: %d   train loss: %f" % (it, train_loss.item()))

    if it % 500 == 0:  # 모델 저장 로직 보존
        if not os.path.isdir(model_save_path):
            os.makedirs(model_save_path)
        torch.save(model.state_dict(), model_save_path + 'model_%d.pt' % it)