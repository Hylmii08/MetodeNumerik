# Numerical Methods for Engineers — Chapter 11
## Special Matrices & Gauss-Seidel (Soal 11.1 – 11.28)

> **Buku:** *Numerical Methods for Engineers*, Chapra & Canale  
> **Topik:** Special Matrices, Tridiagonal Systems, Cholesky Decomposition, Gauss-Seidel Method  
> **Library:** NumPy, SciPy, Matplotlib

---

## 📁 Struktur Repositori

```
numerical-methods-ch11/
├── README.md                ← Dokumentasi lengkap
├── prob_11_01.py            ← LU Decomposition & Thomas Algorithm
├── prob_11_02.py            ← Matrix Inverse via LU + Unit Vectors
├── prob_11_03.py            ← Thomas Algorithm (Crank-Nicolson 5×5)
├── prob_11_04.py            ← Validasi Cholesky: [L][L]^T = [A]
├── prob_11_05.py            ← Cholesky Decomposition (Symmetric System)
├── prob_11_06.py            ← Cholesky By Hand (Step-by-Step)
├── prob_11_07.py            ← Cholesky of Sparse/Diagonal Matrix
├── prob_11_08.py            ← Gauss-Seidel + Overrelaxation (λ=1.2)
├── prob_11_09.py            ← Gauss-Seidel: Reactor Concentration System
├── prob_11_10.py            ← Jacobi vs Gauss-Seidel Comparison
├── prob_11_11.py            ← Gauss-Seidel Convergence/Divergence Demo
├── prob_11_12.py            ← Gauss-Seidel with Underrelaxation (λ=0.95)
├── prob_11_13.py            ← Gauss-Seidel with Overrelaxation (λ=1.2)
├── prob_11_14.py            ← Gauss-Seidel Analysis: Slopes ±1
├── prob_11_15.py            ← Identify Convergent vs Divergent Sets
├── prob_11_16.py            ← Condition Number (Row-Sum Norm)
├── prob_11_17.py            ← Nonlinear Simultaneous Equations (SciPy)
├── prob_11_18.py            ← Electronics Production Run (Linear System)
├── prob_11_19.py            ← Hilbert Matrix (10×10) Condition Number
├── prob_11_20.py            ← Vandermonde Matrix System
├── prob_11_21.py            ← Augmented Matrix [A|I] & Gauss-Jordan Inverse
├── prob_11_22.py            ← Matrix Form of Equations
├── prob_11_23.py            ← Operations Count: Gauss vs Thomas (Plot)
├── prob_11_24.py            ← User-Friendly Thomas Algorithm Program
├── prob_11_25.py            ← User-Friendly Cholesky Program
├── prob_11_26.py            ← User-Friendly Gauss-Seidel Program
├── prob_11_27.py            ← BVP Differential Equation → Algebraic System
└── prob_11_28.py            ← Pentadiagonal System Solver
```

---

## 🔧 Requirements

```bash
pip install numpy scipy matplotlib
```

Dijalankan dengan **Python 3.7+**.

---

## 📖 Ringkasan Metode & Hasil

### 🔹 Tridiagonal Systems (11.1 – 11.3)

**Soal 11.1 — LU Decomposition & Thomas Algorithm**

Sistem tridiagonal:
```
[  0.8  -0.4    0  ] [x1]   [ 41 ]
[ -0.4   0.8  -0.4 ] [x2] = [ 25 ]
[  0    -0.4   0.8 ] [x3]   [105 ]
```

- **(a) LU Decomposition**: Faktorkan [A] = [L][U], lalu selesaikan maju-mundur  
- **(b) Thomas Algorithm**: Khusus untuk matriks tridiagonal — hanya O(n) operasi

**Hasil:** x1 ≈ 100, x2 ≈ 115, x3 ≈ 187.5

---

**Soal 11.2 — Inverse via LU + Unit Vectors**

Menghitung matriks invers dengan cara:
- Faktorkan [A] = [L][U]
- Selesaikan [A]{col_j} = {e_j} untuk setiap kolom unit vector e_j

---

**Soal 11.3 — Thomas Algorithm (Crank-Nicolson)**

Sistem 5×5 dari diskretisasi PDE (Crank-Nicolson):
```
diagonal utama: 2.01475
sub-diagonal:  -0.020875
RHS: [4.175, 0, 0, 0, 2.0875]
```

---

### 🔹 Cholesky Decomposition (11.4 – 11.7)

**Metode Cholesky**: Untuk matriks simetris positif-definit (SPD):

$$[A] = [L][L]^T$$

Di mana:
$$L_{ii} = \sqrt{A_{ii} - \sum_{k=1}^{i-1} L_{ik}^2}$$
$$L_{ij} = \frac{A_{ij} - \sum_{k=1}^{j-1} L_{ik}L_{jk}}{L_{jj}}$$

| Soal | Sistem | Keterangan |
|------|--------|------------|
| 11.4 | 3×3 dari Ex.11.2 | Validasi [L][L]^T = [A] |
| 11.5 | 3×3 symmetric | Decompose + solve |
| 11.6 | 3×3 step-by-step | Hitung manual tiap elemen |
| 11.7 | Diagonal sparse | Analisis untuk matriks singular |

---

### 🔹 Gauss-Seidel Method (11.8 – 11.15)

**Metode Gauss-Seidel**: Iterative solver untuk sistem linear:

$$x_i^{(k+1)} = \frac{b_i - \sum_{j<i} a_{ij}x_j^{(k+1)} - \sum_{j>i} a_{ij}x_j^{(k)}}{a_{ii}}$$

**Dengan Relaxation** (parameter λ):
$$x_i^{(k+1)} = \lambda \cdot x_i^{GS} + (1-\lambda) \cdot x_i^{(k)}$$

| λ < 1 | Under-relaxation | Memperlambat, tapi menstabilkan |
|--------|-----------------|--------------------------------|
| λ = 1 | Standard GS     | Normal Gauss-Seidel            |
| λ > 1 | Over-relaxation | Mempercepat konvergensi (SOR)  |

**Kriteria Konvergensi** (diagonal dominance):
$$|a_{ii}| \geq \sum_{j \neq i} |a_{ij}|$$

| Soal | Topik | Parameter |
|------|-------|-----------|
| 11.8 | Tridiagonal | λ=1.2, εs=5% |
| 11.9 | Reaktor kimia | λ=1.0, εs=5%, plot konvergensi |
| 11.10 | Jacobi vs G-S | Perbandingan kecepatan konvergensi |
| 11.11 | Konvergensi vs divergensi | Analisis diagonal dominance |
| 11.12 | Underrelaxation | λ=0.95, εs=5% |
| 11.13 | Overrelaxation | λ=1.2, εs=5% |
| 11.14 | Slopes ±1 | Visualisasi path G-S |
| 11.15 | Tiga set persamaan | Identifikasi mana yang konvergen |

---

### 🔹 Condition Numbers & Ill-Conditioning (11.16, 11.19)

**Condition Number** mengukur sensitivitas solusi terhadap error pada RHS:

$$\text{cond}(A) = \|A\| \cdot \|A^{-1}\|$$

**Row-sum (infinity) norm:**
$$\|A\|_\infty = \max_i \sum_j |a_{ij}|$$

**Hilbert Matrix** (soal 11.19) adalah matriks yang sangat ill-conditioned:
- H[i,j] = 1/(i+j-1)
- Untuk n=10: cond ≈ 10¹³ → ~13 digit presisi hilang!

---

### 🔹 Aplikasi & Pemrograman (11.17 – 11.28)

| Soal | Topik |
|------|-------|
| 11.17 | Nonlinear equations — SciPy fsolve, basin of attraction |
| 11.18 | Produksi elektronik — sistem linear 3×3 |
| 11.19 | Hilbert matrix — condition number analysis |
| 11.20 | Vandermonde matrix — ill-conditioning |
| 11.21 | Augmented matrix [A\|I], Gauss-Jordan inverse |
| 11.22 | Menulis persamaan dalam bentuk matriks |
| 11.23 | **Plot operasi:** Gauss (O(n³)) vs Thomas (O(n)) |
| 11.24 | Program Thomas Algorithm yang user-friendly |
| 11.25 | Program Cholesky yang user-friendly |
| 11.26 | Program Gauss-Seidel yang user-friendly |
| 11.27 | BVP PDE → sistem algebraik + plot konsentrasi |
| 11.28 | Pentadiagonal system solver (bandwidth = 5) |

---

### 🔹 Soal 11.27 — BVP Diffusion-Advection-Decay

PDE:
$$0 = D\frac{d^2c}{dx^2} - U\frac{dc}{dx} - kc$$

Dengan beda hingga (finite difference):
$$\left(\frac{D}{\Delta x^2} + \frac{U}{2\Delta x}\right)c_{i-1} + \left(-\frac{2D}{\Delta x^2} - k\right)c_i + \left(\frac{D}{\Delta x^2} - \frac{U}{2\Delta x}\right)c_{i+1} = 0$$

Parameter: D=2, U=1, k=0.2, c(0)=80, c(10)=0, Δx=2

---

### 🔹 Soal 11.28 — Pentadiagonal Solver

Sistem bandwidth-5 diselesaikan dengan eliminasi maju (tanpa pivoting), analog dengan Thomas Algorithm untuk tridiagonal.

---

## ▶️ Cara Menjalankan

```bash
# Jalankan satu soal
python prob_11_01.py

# Jalankan semua soal
for i in range(1, 29):
    # python prob_11_{i:02d}.py
```

Atau di PowerShell:
```powershell
Get-ChildItem prob_11_*.py | ForEach-Object { python $_.Name }
```

---

## 📊 Hasil Kunci

| Metode | Kompleksitas | Cocok untuk |
|--------|-------------|-------------|
| Thomas Algorithm | O(n) | Tridiagonal saja |
| Cholesky | O(n³/3) | SPD matrices |
| Gauss Elimination | O(2n³/3) | Umum |
| Gauss-Seidel | O(iterations × n²) | Besar, sparse, diagonal dominant |
| Jacobi | O(iterations × n²) | Lebih lambat dari G-S |

---

## 📚 Referensi

- Chapra, S.C. & Canale, R.P. *Numerical Methods for Engineers*, 7th Ed.
- Chapter 11: Special Matrices and Gauss-Seidel
