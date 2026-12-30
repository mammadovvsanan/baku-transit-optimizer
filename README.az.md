# Baku Transit Optimizer

[English](README.md)

Ağıllı şəhər nəqliyyat analitikası — zolaq infrastruktur auditi. Dərin öyrənmə layihəsi.

## Nə edir

Trafik kamerası görüntüsünə baxıb, hər yol seqmenti üçün "burda fiziki olaraq
yeni bir avtobus zolağı yaradıla bilərmi?" sualına rəqəmlə cavab verir.
Gözlə yox, ölçərək.

## Necə işləyir

- **Data:** UA-DETRAC, real trafik kamerası görüntüləri, YOLO formatında
- **Model:** YOLOv8s, Colab-da (Tesla T4) hazır modeldən fine-tune — mAP50 = 0.993, mAP50-95 = 0.835
- Hər maşının real enini (metrlə) 4-nöqtəli homografiya ilə ölçüb, qalan
  boşluğu standart avtobus zolağı tələbi (3.0m) ilə tutuşdurur
- Kalibrasiya tam avtomatik — maşınların öz real enindən (~1.8m) miqyas
  hesablanır, kamera-əsaslı JSON yaddaş var (hər kamera bir dəfə kalibrasiya olunur)
- Auto-snap (Hough Line) ilə kalibrasiya nöqtələri düzəldilir
- Qərar ani kadra yox, video-boyu ortalamaya əsaslanır
- Nəticə müsbətdirsə, tövsiyə olunan zolaq video üzərində göstərilir

## Nəticə

Düzəliş edilmiş son versiyada sınanan seqmentdə (4 zolaq, ölçülən en 11.50 m) avtobus zolağı **tövsiyə olunmur**: hər zolağa 2.13 m qalır, minimum isə 2.5 m-dir.

![Köhnə overlay nümunəsi](images/old_overlay_example.jpeg)

*Yuxarıdakı şəkil köhnə, səhv hesablama ilə alınmış nümunədir: yalnız vizuallaşdırmanı göstərir, real tövsiyə deyil.*

## Fayllar

`Baku_Transit_Optimizer.ipynb` — bütün proses burdadır: Colab-da data və
model işi, sonra yerli mühitdə tətbiq. Yolda tutduğum səhvlər, atdığım
fikirlər də var (niyə atdığımla birlikdə).

`app.py` — Streamlit dashboard (`streamlit run app.py`).
`main.py`-ni işə salmaq üçün öz videonuzu `test_video5.mp4` adı ilə əsas qovluğa qoyun.

## Necə gəldi bura

| Nə | Fayl | Qısa |
|---|---|---|
| 1 | `01_data_download_eda.py` | Endirmə + EDA — sinif ID-ləri qarışmışdı, tapıb düzəltdim |
| 2 | `02_split_train_valid.py` | Train/valid bölgüsü (15%) |
| — | *(Colab)* | Fine-tuning, baseline müqayisəsi cəhdi ki alınmadı |
| 3 | `03_finetuned_detection.py` | İlk sınaq öz dashcam-ımda, domain shift üzə çıxdı |
| — | *(kod itib)* | Ani-kadr audit — eyni yer bir neçə saniyədə həm boş, həm dolu çıxırdı, tərk etdim |
| 4 | `04_infrastructure_audit.py` | Video-boyu ortalamaya keçid |
| 5 | `05.py` | Əl ilə 2-nöqtə kalibrasiya |
| 6 | `06.py` | Homografiya, perspektiv düzəlişi |
| 7 | `07.py` | Kalibrasiya yaddaşı (JSON) |
| 8 | `08.py` | Auto-snap kalibrasiya |
| 9 | `09.py` | Poliqon filtri, əvvəl/sonra overlay |
| 10 | `10.py` | Çoxzolaqlı kalibrasiya |
| — | *(çıxarıldı)* | Sürət izləmə — FPS-i çox aşağı saldı |
| son | `main.py` | Tam avtomatik miqyaslama |

## Qovluq

```
baku-transit-optimizer/
│
├── best.pt
├── app.py
├── requirements.txt
├── colab_training.ipynb
├── main.py                       ← buradan başla
├── Baku_Transit_Optimizer.ipynb
├── README.md
│
├── calibrations/
├── images/
│
└── archive_old_versions/
    ├── 01_data_download_eda.py
    ├── 02_split_train_valid.py
    ├── ...
    └── 10.py
```

## Nəticələr

mAP50 0.993, mAP50-95 0.835. ~3,085 şəkil, ~76,700 annotasiya. car/bus/truck/van.

Sabitlik üçün eyni videoda bir neçə dəfə sınadım — fərq ≤0.02m qaldı
(bir istisna olmaqla), yəni metod təkrarlana bilir. Detallar notebook-da.

## Nələr işləmir hələ / bilirəm ki var

- Dashcam kimi başqa bucaqlarda model zəifləyir (domain shift)
- `bus` sinfi az olduğu üçün (353-ə qarşı car 64,058) bəzən `van` ilə qarışır
- Homografiya yalnız düz yollarda düzgün işləyir
- Ən ilk audit versiyalarının kodu itib, yalnız skrinşotlar qalıb
- Kalibrasiya nöqtələrini üfüqə çox yaxın seçsən, xəta böyüyür

- Miqyas orta avtomobil eninin 1.8m olması fərziyyəsinə əsaslanır
- Boşluq hər zolağı 3.5m qəbul edir; real zolaq dardırsa, boşluq şişirdilmiş ola bilər
- Train/valid bölgüsü kadr üzrə təsadüfidir; oxşar kadrlar hər iki hissəyə düşə bildiyi üçün mAP yüksək görünə bilər

## Sonra

- Semantik seqmentasiya ilə müqayisə
- Bir neçə kameranı bir xəritədə birləşdirmək
- `bus` üçün əlavə data
