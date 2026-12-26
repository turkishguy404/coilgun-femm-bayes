# Reluktans Coilgun: FEMM + PyTorch + Bayesian Optimizasyon

TÜBİTAK 2204-A için yalnızca simülasyona dayalı bir proje. Tek kademeli reluktans coilgun'da mermi tipinin (masif çelik, yarıklı çelik, tel demeti, ferrit) ve bobin tasarımının enerji verimine etkisini inceler. Üç şarj gerilimi (30/40/50 V) ve dört mermi tipi için sonuçlar hesaplanmıştır. **Hiçbir deneysel ölçüm yoktur; tüm değerler simülasyon sonucudur.**

## Yöntem
- **FEMM (pyfemm):** Eksenel simetrik manyetostatik model. Bobin endüktansı ve kuvvet, konum ve amper-sarım düzeyine göre tablolanır. Girdap akımı etkisi 50 Hz harmonik çözümlerle düzeltme çarpanı olarak eklenir.
- **PyTorch:** Kondansatör boşalması, bobin akımı ve mermi hareketi 4. mertebe Runge-Kutta ile toplu çözülür.
- **Bayesian optimizasyon:** Matern 5/2 ARD Gauss süreci ve Expected Improvement; ızgara ve rastgele aramayla karşılaştırılır (4480 tasarımlık ızgara).

## Klasör yapısı
| Yol | İçerik |
|---|---|
| `params.py` | Tüm sabitler ve arama uzayı |
| `femm2.py`, `tablolar.py` | FEMM modeli ve tablo üretimi (Windows + FEMM 4.2 gerekir) |
| `dogrulama.py` | Wheeler, ağ yakınsaması, simetri, frekans testleri |
| `dynamics2.py` | Devre-hareket modeli ve amaç fonksiyonu |
| `gp_bo.py`, `analiz_bo.py`, `analiz.py`, `analiz_sekil23.py`, `sekil1.py` | Optimizasyon, analiz ve şekiller |
| `duyarlilik_femm.py`, `duyarlilik_analiz.py`, `sekil8.py` | Kütle, akım sınırı, frekans ve malzeme duyarlılığı |
| `tablolar_duyarlilik/` | Duyarlılık için ek FEMM tabloları ve testler |
| `tablolar/` | Hazır FEMM tabloları (.npz) |
| `sonuclar/` | JSON sonuçlar, şekiller, `izgara_sonuclari.csv` |

## Kurulum ve çalıştırma
```
python -m venv venv
venv\Scripts\activate
pip install numpy scipy matplotlib torch pyfemm
```
Hazır tablolarla (FEMM gerekmez):
```
python analiz_bo.py solid
python analiz_bo.py slot
python analiz_bo.py wire
python analiz_bo.py ferrite
python analiz.py
python duyarlilik_analiz.py
python sekil8.py
```
30 ve 50 V karşılaştırması: `python analiz_bo.py solid --v 30`
- Tabloları yeniden üretmek için FEMM 4.2 kurulu olmalıdır (yaklaşık 2,5 saat): `python tablolar.py`
- Doğrulama testleri (FEMM gerekir): `python dogrulama.py`
- Ek duyarlılık çözümleri (FEMM gerekir, yaklaşık 20 dakika): `duyarlilik_femm.bat`

Sürümler: FEMM çözümleri Python 3.15 ve pyfemm 0.1.3; analiz Python 3.13, torch 2.16 ve numpy 2.5.3.

## Başlıca sonuçlar (40 V, hesaplanan)
En iyi verim: masif çelik %6,18; yarıklı çelik %6,94; tel demeti %5,73; ferrit %0,80. Verim kondansatörün ilk enerjisine göre tanımlıdır. Bayesian arama ızgaradaki en iyinin %95'ine ortalama 20–32 değerlendirmede ulaşırken rastgele arama çoğunlukla ulaşamamıştır. 50 Hz'de yarıklı çelikteki üstünlüğün yaklaşık yarısı varsayılan %8 kütle azalmasından gelir.

Girdap akımı 190 Hz'de hesaplandığında (30 mm bobin) masif çelik %4,54'e, yarıklı çelik %6,54'e iner; yarıklı çelik yine en verimlidir.

## Varsayımlar ve sınırlamalar
Yarıklı mermi iletkenliği 0,2 kat ve kütle ×0,92; tel demeti dolgu 0,8; ferrit µr=2000, Bs=0,45 T, 4800 kg/m³; ana sonuçlarda girdap akımı 50 Hz (alt sınır); akım yoğunluğu sınırı 60 A/mm². Wheeler farkı %3–8. Ağ 87 bin düğüme inceltildiğinde kuvvet en çok %0,2 değişir.

## Yapay zekâ kullanımı
Python/FEMM kodu ve rapor metni Claude (Anthropic) ile hazırlanmıştır. Devre simülasyonları, ızgara taraması ve optimizasyon karşılaştırması Claude'un bulut ortamında, FEMM çözümleri proje sahibinin bilgisayarında çalıştırılmıştır.
