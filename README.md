# Benchmark Perkalian Matriks Paralel

Program ini digunakan untuk membandingkan performa perkalian matriks secara sequential dan paralel menggunakan Python, NumPy, serta multiprocessing dengan ProcessPoolExecutor.

## Apa yang dilakukan program ini?

Program ini membuat matriks acak berukuran $n \times n$ lalu mengukur:
- waktu eksekusi perkalian matriks secara sequential
- waktu eksekusi perkalian matriks secara paralel dengan beberapa jumlah worker
- speedup dan efficiency hasil benchmark
- validasi hasil apakah paralel dan sequential menghasilkan output yang sama

Program ini cocok untuk dipakai sebagai contoh implementasi algoritma paralel pada mata kuliah Algoritma Paralel.

## Persyaratan

Pastikan Python sudah terinstall di sistem Anda.

Program ini membutuhkan paket berikut:
- Python 3.10+
- numpy
- threadpoolctl

## Cara install dependency

Jika Anda belum punya environment virtual, buat dulu:

```powershell
python -m venv .venv
```

Aktifkan virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependency:

```powershell
pip install numpy threadpoolctl
```

## Cara menjalankan program

Jalankan program dengan ukuran matriks dan jumlah worker yang diinginkan.

Contoh sederhana:

```powershell
python matrix_parallel_benchmark.py --sizes 100 --workers 1 2
```

Contoh dengan beberapa ukuran dan worker:

```powershell
python matrix_parallel_benchmark.py --sizes 100 500 1000 2000 --workers 1 2 4 8
```

Opsional: tentukan file output CSV:

```powershell
python matrix_parallel_benchmark.py --sizes 100 500 1000 2000 --workers 1 2 4 8 --output hasil_benchmark_matrix.csv
```

## Hasil output

Program akan mencetak hasil benchmark ke terminal dan menyimpan hasilnya ke file CSV.

File hasil default:
- hasil_benchmark_matrix.csv

## Penjelasan parameter

- `--sizes`: daftar ukuran matriks yang akan diuji
- `--workers`: daftar jumlah worker yang digunakan untuk versi paralel
- `--output`: nama file CSV hasil benchmark
- `--seed`: nilai seed untuk menghasilkan matriks acak yang konsisten

## Catatan

Program ini menggunakan:
- NumPy untuk operasi matriks
- ProcessPoolExecutor untuk menjalankan perhitungan secara paralel
- memmap untuk mengurangi overhead pengiriman data antar proses

Jika Anda ingin, Anda juga bisa mengubah ukuran matriks atau jumlah worker agar sesuai dengan spesifikasi mesin yang Anda gunakan.
