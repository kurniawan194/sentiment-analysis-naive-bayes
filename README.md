# Sentiment Analysis using Naive Bayes

Project UAS klasifikasi sentimen komentar menggunakan algoritma Naive Bayes.

---

## Identitas Mahasiswa
- **Nama** : Kurniawan Syahputra  
- **NIM**  : 23146019  

---

## Dataset
Dataset berisi komentar pengguna dengan label:
- **0** = Negatif
- **1** = Netral
- **2** = Positif

---

## Tahapan
1. Preprocessing teks  
2. Pembagian data (80:20)  
3. Pelatihan Naive Bayes  
4. Evaluasi model  

---

## Cara Menjalankan
```bash
pip install -r requirements.txt
python preprocessing.py
python train_model.py
python evaluate_model.py
