import cv2
import numpy as np
import os
import torch

from code.lecture6.function import conv_bn_relu


def load_semantic_seg_data(img_path, gt_path, size=256):
    VOC_COLORMAP = [[0, 0, 0], [0, 0, 128], [0, 128, 0], [0, 128, 128], [128, 0, 0], [128, 0, 128],
                    [128, 128, 0], [128, 128, 128], [0, 0, 64], [0, 0, 192], [0, 128, 64], [0, 128, 192],
                    [128, 0, 64], [128, 0, 192], [128, 128, 64], [128, 128, 192], [0, 64, 0], [0, 64, 128],
                    [0, 192, 0], [0, 192, 128], [128, 64, 0]]

    img_names = os.listdir(img_path)
    gt_names = os.listdir(gt_path)

    imgs = np.zeros(shape = (len(img_names), size, size, 3), dtype=np.uint8)
    gts = np.zeros((len(img_names), size, size, 3), dtype=np.uint8)

    for it in range(len(img_names)):
        print("img %d / %d " %(it, len(img_names)))
        img = cv2.imread(img_path + img_names[it])
        img = cv2.resize(img, (size, size))
        imgs[it, :, :, :] = img

    for it in range(len(gt_names)):
        print("gt %d / %d " %(it, len(gt_names)))
        gt = cv2.imread(gt_path + gt_names[it])
        gt_index = np.zeros(shape=(gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
        for ic in range(len(VOC_COLORMAP)):
            code = VOC_COLORMAP[ic]
            gt_index[np.where(np.all(gt == code, axis=-1))] = ic

        gt_index = cv2.resize(gt_index, (size, size), interpolation=cv2.INTER_NEAREST)
        gts[it, :, :, :] = gt_index

def Mini_batch_training_Seg(train_img, gt, batch_size, size=256):
    batch_img = np.zeros((batch_size, size, size, 3))
    batch_gt = np.zeros((batch_size, size, size, 1))

    rand_num = np.random.randint(0, train_img.shape[0], size=batch_size)

    for it in range(batch_size):
        temp = rand_num[it]
        batch_img[it, :, :, :] = (train_img[temp, :, :] / 255.0) * 2 - 1
        batch_gt[it] = gt[temp, :, :, 0:1]

    return batch_img, batch_gt

class UNet(nn.Module):
    def __init__(self, class_num = 21):
        super(UNet, self).__init__()
        self.en_b1 = torch.nn.Sequential(
            conv_bn_relu(3, 64),
            conv_bn_relu(64, 64),
        )

        self.enc_b2 = torch.nn.Sequential(
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            conv_bn_relu(64, 128),
            conv_bn_relu(128, 128),
        )

        self.enc_b3 = torch.nn.Sequential(
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            conv_bn_relu(128, 256),
            conv_bn_relu(256, 256),
        )

        self.enc_b4 = torch.nn.Sequential(
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            conv_bn_relu(256, 512),
            conv_bn_relu(512, 512),
        )

        self.enc_b5 = torch.nn.Sequential(
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
        )

        self.dec_b1 = torch.nn.Sequential(
            conv_bn_relu(1024, 512),
            conv_bn_relu(512, 512),
        )

        self.dec_b2 = torch.nn.Sequential(
            conv_bn_relu(768, 256),
            conv_bn_relu(256, 256),
        )

        self.dec_b3 = torch.nn.Sequential(
            conv_bn_relu(384, 128),
            conv_bn_relu(128, 128),
        )

        self.dec_b4 = torch.nn.Sequential(
            conv_bn_relu(192, 64),
            conv_bn_relu(64, 64),
        )

        self.up2x = torch.nn.Upsample(scale_factor=2, mode='bilinear')

        self.predict = torch.nn.Conv2d(64, class_num, kernel_size=(1,1))

    def forward(self, x):
        x_b1 = self.en_b1(x)
        x_b2 = self.enc_b2(x_b1)
        x_b3 = self.enc_b3(x_b2)
        x_b4 = self.enc_b4(x_b3)
        x = self.enc_b5(x_b4)

        x = self.up2x(x)
        x = torch.cat([x, x_b4], dim=1)
        x = self.dec_b1(x)

        x = self.up2x(x)
        x = torch.cat([x, x_b3], dim=1)
        x = self.dec_b2(x)

        x = self.up2x(x)
        x = torch.cat([x, x_b2], dim=1)
        x = self.dec_b3(x)

        x = self.up2x(x)
        x = torch.cat([x, x_b1], dim=1)
        x = self.dec_b4(x)

        x = self.predict(x)

        return x

class FCN_32S(torch.nn.Module):
    def __init__(self, class_num=21):  # class 개수 = 10라는 걸 알고있으니 default 값으로 설정
        super(FCN_32S, self).__init__()
        self.vgg_part1 = torch.nn.Sequential(
            conv_bn_relu(3, 64),
            conv_bn_relu(64, 64),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),

            conv_bn_relu(64, 128),
            conv_bn_relu(128, 128),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),

            conv_bn_relu(128, 256),
            conv_bn_relu(256, 256),
            conv_bn_relu(256, 256),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.vgg_part2 = torch.nn.Sequential(
            conv_bn_relu(256, 512),
            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.vgg_part3 = torch.nn.Sequential(
            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            conv_bn_relu(512, 512),
            torch.nn.MaxPool2d(kernel_size=2, stride=2), #

            conv_bn_relu(512, 4096, k_size=1, p_size=0),
            conv_bn_relu(4096, 4096, k_size=1, p_size=0),
            torch.nn.Conv2d(4096, class_num, kernel_size=(1,1)),
        )

        self.up_conv1 = torch.nn.ConvTranspose2d(class_num, class_num, kernel_size=64, stride=32, padding=16)

    def forward(self, x):
        x = self.vgg_part1(x)
        x = self.vgg_part2(x)
        x = self.vgg_part3(x)

        x = self.up_conv1(x)

        return x  # output

    class FCN_8S(torch.nn.Module):
        def __init__(self, class_num=21):  # class 개수 = 10라는 걸 알고있으니 default 값으로 설정
            super(FCN_8S, self).__init__()
            self.vgg_part1 = torch.nn.Sequential(
                conv_bn_relu(3, 64),
                conv_bn_relu(64, 64),
                torch.nn.MaxPool2d(kernel_size=2, stride=2),

                conv_bn_relu(64, 128),
                conv_bn_relu(128, 128),
                torch.nn.MaxPool2d(kernel_size=2, stride=2),

                conv_bn_relu(128, 256),
                conv_bn_relu(256, 256),
                conv_bn_relu(256, 256),
                torch.nn.MaxPool2d(kernel_size=2, stride=2),
            )

            self.vgg_part2 = torch.nn.Sequential(
                conv_bn_relu(256, 512),
                conv_bn_relu(512, 512),
                conv_bn_relu(512, 512),
                torch.nn.MaxPool2d(kernel_size=2, stride=2),
            )

            self.vgg_part3 = torch.nn.Sequential(
                conv_bn_relu(512, 512),
                conv_bn_relu(512, 512),
                conv_bn_relu(512, 512),
                torch.nn.MaxPool2d(kernel_size=2, stride=2),  #

                conv_bn_relu(512, 4096, k_size=1, p_size=0),
                conv_bn_relu(4096, 4096, k_size=1, p_size=0),
                torch.nn.Conv2d(4096, class_num, kernel_size=(1, 1)),
            )

            self.predict_part1 = torch.nn.Conv2d(256, class_num, kernel_size=(1, 1))
            self.predict_part2 = torch.nn.Conv2d(512, class_num, kernel_size=(1, 1))

            self.up_conv_2x_1 = torch.nn.ConvTranspose2d(class_num, class_num, kernel_size=4, stride=2, padding=1)
            self.up_conv_2x_2 = torch.nn.ConvTranspose2d(class_num, class_num, kernel_size=4, stride=2, padding=1)
            self.up_conv_8x = torch.nn.ConvTranspose2d(class_num, class_num, kernel_size=16, stride=8, padding=4)

        def forward(self, x):
            x = self.vgg_part1(x)
            x_part1 = self.predict_part1(x)

            x = self.vgg_part2(x)
            x_part2 = self.predict_part2(x)

            x = self.vgg_part3(x)
            x = self.up_conv_part3(x)
            x = x + x_part2

            x = self.up_conv_part2(x)
            x = x + x_part1

            x = self.up_conv_8x(x)

            return x  # output

