# Sahte Banknot Tespiti

Makine öğrenmesi ve derin öğrenme yöntemleri kullanılarak sahte banknotların tespiti.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-DL-red.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Genel Bakış

Bu proje, hem geleneksel makine öğrenmesi hem de derin öğrenme yaklaşımlarını kullanarak sahte banknotların tespitini amaçlamaktadır. Farklı model mimarileri karşılaştırılarak en iyi performans gösteren yöntem belirlenmiştir.

## Veri Seti

### Kaynak
Kaggle'dan elde edilen "Indian Currency Real vs Fake Notes Dataset" kullanılmıştır.

### Veri İstatistikleri
- **Toplam Görüntü**: 7,442
- **Gerçek**: 4,937 (%66.3)
- **Sahte**: 2,505 (%33.7)
- **Format**: JPEG/PNG (çoğunlukla 640x480 boyutlarında)

### Veri Bölümleme
Stratifiye örnekleme yöntemi kullanılarak:
- **Eğitim Seti**: 5,209 görüntü (%70)
- **Doğrulama Seti**: 1,116 görüntü (%15)
- **Test Seti**: 1,117 görüntü (%15)

### Ön İşleme
- Yeniden boyutlandırma: 224x224 piksel
- Normalizasyon: Piksel değerleri [0, 1] aralığına
- Veri artırma: Rotasyon, kaydırma, zoom, yatay çevirme

## Kullanılan Modeller

### Geleneksel Makine Öğrenmesi
- **LBP + Random Forest** - Local Binary Pattern özellik çıkarma + Random Forest sınıflandırma
- **HOG + SVM** - Histogram of Oriented Gradients + Support Vector Machine

### Derin Öğrenme
- **ResNet50** - Residual Networks mimarisi
- **EfficientNet-B3** - Efficient Network mimarisi

## Model Performansı Karşılaştırması

### Detaylı Sonuçlar

| Model | Accuracy | Precision | Recall | F1-Score | AUC | Eğitim Süresi |
|-------|----------|-----------|--------|----------|-----|---------------|
| **LBP + Random Forest** | **94.81%** | **0.9417** | **0.9016** | **0.9212** | **0.9877** | ~13.93 dk |
| **ResNet50** | 93.82% | 0.9276 | 0.8856 | 0.9061 | 0.9811 | ~2.00 dk |
| **HOG + SVM** | 93.02% | 0.9357 | 0.8511 | 0.8914 | 0.9770 | ~3.43 dk |
| **EfficientNet-B3** | 73.14% | 0.8333 | 0.2527 | 0.3878 | 0.7461 | ~27.85 dk |

### Model Tipi Karşılaştırması

| Kategori | Ortalama Accuracy | Ortalama F1-Score | Ortalama AUC | Ortalama Eğitim Süresi |
|----------|-------------------|-------------------|--------------|------------------------|
| **Geleneksel ML** | 93.91% | 0.9063 | 0.9823 | 13.93 dakika |
| **Derin Öğrenme** | 83.48% | 0.6469 | 0.8636 | 2.72 dakika |

### Önemli Bulgular
- **En İyi Performans**: LBP + Random Forest (%94.81 accuracy)
- **Performans Farkı**: Geleneksel ML, Derin Öğrenme'den %10.43 daha yüksek doğruluk
- **AUC Farkı**: Geleneksel ML, Derin Öğrenme'den %11.87 daha iyi
- **Hız**: Derin Öğrenme modelleri (EfficientNet-B3 hariç) 5.1 kat daha hızlı eğitim
- **Beklenmedik Sonuç**: EfficientNet-B3'ün düşük performansı ve uzun eğitim süresi

## Özellikler

- Çoklu model mimarisi karşılaştırması
- Klasik ML ve Deep Learning yaklaşımları
- Confusion matrix görselleştirme
- ROC-AUC eğrisi analizi
- Feature extraction (LBP, HOG)
- Transfer learning (ResNet50, EfficientNet-B3)
- Kapsamlı performans değerlendirmesi

## Kurulum

### Gereksinimler
- Python 3.8 veya üzeri
- 8GB+ RAM
- GPU (önerilir, derin öğrenme modelleri için)

### Kurulum Adımları

1. Repository'yi klonlayın
```bash
git clone https://github.com/sema-c/banknote-authentication.git
cd banknote-authentication
```

2. Sanal ortam oluşturun
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# veya
venv\Scripts\activate  # Windows
```

3. Bağımlılıkları yükleyin
```bash
pip install -r requirements.txt
```

## Kullanım

### Jupyter Notebook ile Eğitim
```bash
jupyter notebook notebooks/training.ipynb
```

### LBP + Random Forest ile Tahmin
```python
import joblib
import cv2
from skimage.feature import local_binary_pattern

# Model yükle
model = joblib.load('models/lbp_random_forest.pkl')

# Görüntüyü yükle ve LBP özelliklerini çıkar
image = cv2.imread('banknote.jpg', cv2.IMREAD_GRAYSCALE)
lbp = local_binary_pattern(image, P=8, R=1, method='uniform')
features = lbp.flatten().reshape(1, -1)

# Tahmin
prediction = model.predict(features)
probability = model.predict_proba(features)

print(f"Tahmin: {'Sahte' if prediction[0] == 1 else 'Gerçek'}")
print(f"Güven: {max(probability[0])*100:.2f}%")
```

### Deep Learning ile Tahmin
```python
import tensorflow as tf
import numpy as np

# Model yükle
model = tf.keras.models.load_model('models/resnet50_model.h5')

# Görüntüyü hazırla
image = tf.keras.preprocessing.image.load_img('banknote.jpg', target_size=(224, 224))
image_array = tf.keras.preprocessing.image.img_to_array(image) / 255.0
image_array = np.expand_dims(image_array, axis=0)

# Tahmin
prediction = model.predict(image_array)
class_pred = int(prediction[0][0] > 0.5)

print(f"Tahmin: {'Sahte' if class_pred == 1 else 'Gerçek'}")
print(f"Güven: {prediction[0][0]*100:.2f}%")
```

## Proje Yapısı
```
banknote-authentication/
├── notebooks/              # Jupyter notebook'lar
│   ├── eda.ipynb          # Keşifsel veri analizi
│   ├── ml_training.ipynb  # ML model eğitimi
│   └── dl_training.ipynb  # DL model eğitimi
├── src/                    # Kaynak kodlar
│   ├── train_ml.py        # ML eğitim scripti
│   ├── train_dl.py        # DL eğitim scripti
│   ├── predict.py         # Tahmin scripti
│   └── utils.py           # Yardımcı fonksiyonlar
├── data/                   # Veri seti
│   ├── raw/               # Ham veri
│   └── processed/         # İşlenmiş veri
├── models/                 # Eğitilmiş modeller
│   ├── lbp_random_forest.pkl
│   ├── hog_svm.pkl
│   ├── resnet50.h5
│   └── efficientnet_b3.h5
├── results/                # Sonuçlar
│   ├── confusion_matrices/
│   ├── roc_curves/
│   ├── comparison_plots/
│   └── performance_metrics.csv
├── docs/                   # Dökümanlar
│   └── REPORT.md          # Detaylı rapor
├── requirements.txt        # Python bağımlılıkları
├── .gitignore             # Git ignore
├── LICENSE                # MIT Lisansı
└── README.md              # Bu dosya
```

## Metodoloji

### Veri Ön İşleme
- Görüntü yeniden boyutlandırma (224x224)
- Normalizasyon ([0, 1] aralığı)
- Stratifiye veri bölümleme
- Veri artırma teknikleri

### Geleneksel ML Yaklaşımı
**LBP (Local Binary Pattern):**
- Doku tabanlı özellik çıkarma
- 8 komşu, yarıçap 1 parametreleri
- Uniform pattern kullanımı

**HOG (Histogram of Oriented Gradients):**
- Gradient tabanlı özellik çıkarma
- Banknot güvenlik özelliklerini yakalama

**Sınıflandırma:**
- Random Forest (100 ağaç)
- SVM (RBF kernel)
- Grid Search ile hyperparameter tuning

### Derin Öğrenme Yaklaşımı
**Transfer Learning:**
- ImageNet ağırlıklarıyla başlatma
- Fine-tuning stratejileri

**Eğitim:**
- Adam optimizer
- Binary cross-entropy loss
- Early stopping
- Learning rate scheduling

## Sonuçlar ve Tartışma

### Neden Geleneksel ML Daha İyi Performans Gösterdi?

1. **Doku Tabanlı Problem**: Sahte banknot tespiti, temel olarak ince dokusal farklılıkların tespitidir. LBP gibi doku tanımlayıcılar bu görev için özel olarak tasarlanmıştır.

2. **Veri Seti Boyutu**: 7,442 görüntülük veri seti, derin öğrenme için sınırlıdır. Geleneksel ML daha az veriyle iyi genelleme yapabilir.

3. **Özellik Mühendisliği**: LBP ve HOG, banknot güvenlik özelliklerini yakalamak için uygun özellikler çıkarır.

4. **Overfitting**: EfficientNet-B3'ün düşük performansı, transfer learning'e rağmen küçük veri setinde overfitting'e işaret ediyor.

### Pratik Öneriler

- **Gerçek Zamanlı Sistemler**: LBP + Random Forest (hızlı eğitim ve yüksek doğruluk)
- **Kısıtlı Kaynaklar**: HOG + SVM (iyi performans, düşük bellek kullanımı)
- **Büyük Veri Setleri**: ResNet50 (veri miktarı arttıkça performans iyileşebilir)

