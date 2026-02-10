# Advanced Deep Learning Programming

PyTorch 프레임워크를 사용하여 딥러닝의 기초 최적화 원리부터 최신 논문 기반의 컴퓨터 비전 아키텍처까지 단계별로 학습하고 구현한 코드 저장소입니다.

## 폴더 구성 및 학습 내용

### 1. Basics
데이터의 시각적 분포 이해와 경사하강법(Gradient Descent)의 기본 원리를 실습합니다.

- **gauss_visualizer.py**: `numpy.random.normal`을 이용해 2차원 가우시안 분포 데이터를 생성하고 OpenCV 좌표계에 시각화하여 데이터 중심(mu)과 퍼짐(sigma)의 관계를 학습합니다.
- **noise_to_target.py**: 랜덤 노이즈 텐서에 MSE Loss와 그래디언트 업데이트(`random_tensor - lr * grad`)를 적용하여 타겟 이미지로 최적화되는 과정을 구현합니다.

### 2. NeuralNet
다층 퍼셉트론(MLP)의 비선형 분류 능력과 레이어 깊이에 따른 진화를 다룹니다.

- **binary_mlp.py**:
  - V1: 단일 레이어와 Sigmoid를 사용한 기초 선형 분류
  - V2: 은닉층 추가를 통한 레이어 심화
  - V3: ReLU 활성화 함수 도입으로 기울기 소실(Gradient Vanishing) 문제를 해결한 심층 신경망 구현

### 3. AlexNet
본격적인 Deep Learning 시대를 연 아키텍처를 구현하고 GPU 가속 학습을 적용합니다.

- **AlexNet_function.py**: 11x11 대형 커널과 5개의 Conv 레이어, Dropout이 포함된 MLP 구조를 설계합니다.
- **AlexNet_main.py**: zipfile을 이용한 데이터 로딩과 `torch.cuda`를 통한 GPU 가속 연산 파이프라인을 구축합니다.

### 4. Attention
모델이 특정 피처에 가중치를 두어 핵심 정보에 집중하게 하는 기법을 실습합니다.

- **function.py / main.py**: ResNet 구조에 SE(Squeeze-and-Excitation) 모듈 등을 통합하여 채널 간 관계를 재보정하는 어텐션 메커니즘을 학습합니다.

### 5. Augmentation
데이터 부족 문제를 극복하고 모델의 일반화 성능을 높이는 기법을 학습합니다.

- **Data Augmentation.py**: OpenCV를 활용하여 Flip(반전), Rotation(회전) 등의 전처리를 미니 배치 학습 루프에 실시간으로 적용합니다.

### 6. CNN
공간 정보를 보존하는 컨볼루션 레이어 활용법과 효율적인 모델 관리법을 다룹니다.

- **cnn_function.py**: Sequential 모듈을 이용한 구조화된 CNN 아키텍처 및 특징 추출(Feature Extraction) 과정을 실습합니다.
- **cnn_main.py**: `state_dict`를 활용한 모델 저장(Save) 및 중단된 지점부터 학습을 재개하는 복구(Restore) 시스템을 구축합니다.

### 7. DenseNet
레이어 간 피처맵 결합을 통해 정보 흐름을 극대화하는 구조를 학습합니다.

- **dense_function.py**: 모든 레이어의 출력을 `torch.cat`으로 결합하는 Dense Block과 채널 수를 압축하는 Transition Layer를 구현합니다.
- **dense_main.py**: `ModuleList`와 반복문을 활용하여 DenseNet-121과 같은 복잡한 레이어 구조를 자동화하여 설계합니다.

### 8. FCN
이미지 내 모든 픽셀의 클래스를 분류하는 Semantic Segmentation 기술을 다룹니다.

- **fcn_network.py**: VGG 백본 기반의 FCN-32s와 정교한 경계 복원을 위한 FCN-8s 모델을 구현합니다.
- **fcn_main.py**: `VOC_COLORMAP`을 활용하여 픽셀 인덱스를 실제 색상으로 매핑하고 예측 결과를 시각화합니다.

### 9. ResNet
잔차 학습(Residual Learning)을 통해 기울기 소실 문제를 극복하고 깊은 망을 학습합니다.

- **resnet_function.py**: 기본 Residual Block과 연산 효율을 위한 Bottleneck 구조를 설계합니다.
- **resnet_main.py**: ResNet-18, 50 및 성능 개선을 위한 Pre-activation 구조의 학습 안정성을 비교합니다.

### 10. U-Net
의료 영상 등에 특화된 대칭적 인코더-디코더 아키텍처를 실습합니다.

- **network_unet_.py**: 인코더의 특징을 디코더로 직접 전달하는 Skip-connection을 통해 픽셀 단위 정밀도를 극대화합니다.
- **main_unet_.py**: 세그멘테이션 평가를 위한 픽셀 정확도(Pixel Accuracy) 측정과 모델 검증 루프를 수행합니다.

### 11. VGG
3x3 소형 필터를 깊게 쌓는 현대적인 신경망 설계 방식의 표준을 학습합니다.

- **vgg_function.py**: 컨볼루션 블록의 반복 구성을 통해 VGG-16, 19 모델의 특징 추출 성능 변화를 실습합니다.

## 주요 학습 포인트

### GPU 가속
- `torch.cuda` 활성화 및 데이터/모델의 텐서 연산 가속화

### 성능 지표
- 분류를 위한 Top-1/Top-5 Accuracy 구현
- 세그멘테이션을 위한 Pixel Accuracy 구현

### 데이터 관리
- 압축 파일(zip)에서 이미지를 직접 로드하여 메모리 효율을 높인 I/O 로직 적용

## 기술 스택

- **프레임워크**: PyTorch
- **컴퓨터 비전**: OpenCV
- **수치 연산**: NumPy
- **하드웨어 가속**: CUDA

## 사전 요구사항

```bash
pip install torch torchvision opencv-python numpy
```

## 사용 방법

각 모듈은 독립적으로 실행 가능합니다. 해당 디렉토리로 이동하여 메인 스크립트를 실행하세요:

```bash
python <module_name>_main.py
```

## 학습 경로

1. **Basics**로 시작하여 기본 최적화 원리를 이해합니다
2. **NeuralNet**과 **CNN**을 통해 딥러닝 핵심 개념을 학습합니다
3. 클래식 아키텍처를 탐구합니다: **AlexNet**, **VGG**, **ResNet**
4. 고급 개념을 학습합니다: **Attention**, **DenseNet**
5. 특화 작업에 적용합니다: 세그멘테이션을 위한 **FCN**, **U-Net**
6. **Augmentation** 기법으로 성능을 향상시킵니다
