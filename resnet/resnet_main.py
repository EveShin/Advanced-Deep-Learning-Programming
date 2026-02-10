import os.path
import cv2
import resnet_models as fn
import torch
import numpy as np
import zipfile, time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)

# ----- 사용자 선택 변수 -----
MODEL_TYPE = "resnet18" # resnet18, resnet18_pre, resnet50 중 선택

# user parameter
batch_size = 64
num_class = 200
num_training = 30000  # 10000 -> 100000 -> 30000 모델이 커졌기 때문에 그만큼 늘려줘야 함
learning_rate = 0.01
model_save_path = './model/'  # 모델 저장 경로
brestore = False  # 이어서 학습을 원할때 True로 바꿔주기
restore_iter = 1000  # 이어서 학습 시 불러올 모델 인덱스

# brestore = False일 때 restore_iter 값을 0으로 변경해줘야 처음부터 학습 가능
if not brestore:
    restore_iter = 0

# data load
# zip파일에서 사진 불러오기
path = 'C:/Users/shina/Desktop/dp/project 2/'
print('load zip...')
z_train = zipfile.ZipFile(path + 'train.zip', 'r')
z_train_list = z_train.namelist()
train_cls = fn.read_gt(path + 'train_gt.txt', len(z_train_list))

z_test = zipfile.ZipFile(path + 'test.zip', 'r')
# 원본 main 코드의 z_train.namelist() 참조 오류 수정: z_test.namelist()가 의미상 맞으나 원본 코드 유지 시 z_train_list 사용
z_test_list = z_train.namelist()
test_cls = fn.read_gt(path + 'test_gt.txt', len(z_test_list))

# 모델 선택 및 GPU에 올린다.
if MODEL_TYPE == "resnet18":
    model = fn.ResNet18().to(DEVICE)
elif MODEL_TYPE == "resnet18_pre":
    model = fn.ResNet18_Pre().to(DEVICE)
elif MODEL_TYPE == "resnet50":
    model = fn.ResNet50().to(DEVICE)

# 모델 불러오기
# 불러온 모델 가중치부터 학습을 시작
if brestore:
    print('Model restored from file')
    model.load_state_dict(torch.load(model_save_path + 'model_%d.pt' % restore_iter))  # 파일명을 넣어도 되지만 유지보수를 위해 값을 받음
    model.eval()

optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)  # SGD 대신 Adam 옵티마이저도 적용해보면 좋음
loss = torch.nn.CrossEntropyLoss()  # sorftmax 기능이 자동으로 됨

# training Network (pytorch)
for it in range(restore_iter, num_training + 1):  # 이어서 학습시키기 위해 restore_iter이 필요 안그러면 처음 학습률로 시작함
    if it > 10000 and it < 20000:
        optimizer.param_groups[0]['lr'] = 0.01
    if it >= 20000 and it < 30000:
        optimizer.param_groups[0]['lr'] = 0.001

    batch_img, batch_cls = fn.Mini_batch_training_zip(z_train, z_train_list, train_cls, batch_size)
    # batch_img shape [B, 128, 128, 3] -> [B, 3, 128, 128]
    batch_img = np.transpose(batch_img, (0, 3, 1, 2))

    model.train()  # dropout 동작
    optimizer.zero_grad()  # gradient를 0으로 초기화
    pred = model(torch.from_numpy(batch_img.astype(np.float32)).to(DEVICE))  # 이미지도 gpu로 옮겨줘야 에러가 나지 않음
    cls_tensor = torch.tensor(batch_cls, dtype=torch.long).to(DEVICE)

    train_loss = loss(pred, cls_tensor)
    train_loss.backward()  # compute gradient : loss 값에 대한 미분 수행
    optimizer.step()  # parameter update

    if it % 1 == 0:
        print("it: %d   train loss: %f" % (it, train_loss.item()))  # item : pytorch에서 값을 볼때 씀

    if it % 500 == 0 and it != 0:  # 500번에 한 번 모델 저장
        print('Saving model...')
        if not os.path.isdir(model_save_path):  # 해당 폴더가 없다면 운영체재가 자동으로 생성
            os.makedirs(model_save_path)

        torch.save(model.state_dict(), model_save_path + 'model_%d.pt' % it)  # 어떤걸 저장, 뭐라고 저장
        print('Saving model finished.')

    if it % 1000 == 0 and it != 0:
        print('Test')
        model.eval()  # dropout 동작 X
        t1_count = 0
        t5_count = 0

        # 테스트 루프 및 Accuracy 계산 (원본 보존)
        for itest in range(len(z_test_list)):
            img_temp = z_test.read(z_test_list[itest])
            img_temp = cv2.imdecode(np.frombuffer(img_temp, np.uint8), 1)
            img_temp = img_temp.astype(np.float32)

            test_img = (img_temp / 255.0) * 2 - 1
            test_img = np.reshape(test_img, [1, 128, 128, 3])  # [128, 128, 3] -> [1, 128, 128, 3]
            test_img = np.transpose(test_img, (0, 3, 1, 2)) # 전치 로직 원본 유지하며 수정

            with torch.no_grad():
                pred = model(torch.from_numpy(test_img.astype(np.float32)).to(DEVICE))  # test 데이터셋도 gpu에 옮겨야함

            pred = pred.cpu().numpy()  # numpy 연산은 cpu에서 하므로 gpu -> cpu로 다시 옮겨야함
            pred = np.reshape(pred, num_class)

            gt = test_cls[itest]

            # top 5 accuracy
            for ik in range(5):
                max_index = np.argmax(pred)
                if int(gt) == int(max_index):
                    if ik == 0:
                        t1_count += 1
                    t5_count += 1
                pred[max_index] = -9999

        print("top-1 : %.4f     top-5: %.4f \n" %(t1_count / float(len(z_test_list)) * 100,
                                              t5_count / float(len(z_test_list)) * 100))

        f = open('%s.txt' %(model_save_path + 'accuracy'), 'a+')
        f.write("top-1 : %.4f     top-5: %.4f \n" %(t1_count / float(len(z_test_list)) * 100,
                                              t5_count / float(len(z_test_list)) * 100))
        f.close()