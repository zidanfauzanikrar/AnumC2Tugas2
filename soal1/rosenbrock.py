"""Fungsi Rosenbrock f(x, y) = 100 (y - x^2)^2 + (1 - x)^2 beserta gradiennya.

Kelas Rosenbrock menghitung banyaknya pemanggilan f dan gradien yang dilakukan
algoritma (n_f dan n_g). Fungsi statis value() dan gradient() tidak ikut
terhitung, dipakai hanya untuk pencatatan hasil (misalnya f akhir dan lintasan).
"""


class Rosenbrock:
    def __init__(self):
        self.n_f = 0
        self.n_g = 0

    def reset(self):
        self.n_f = 0
        self.n_g = 0

    # Perkalian dipakai (bukan operator pangkat) supaya nilai yang terlalu besar
    # menjadi inf dan bukan memunculkan OverflowError. Perbandingan dengan inf
    # atau nan bernilai False sehingga pencarian langkah menolak titik tersebut.
    @staticmethod
    def value(x):
        r = x[1] - x[0] * x[0]
        u = 1.0 - x[0]
        return 100.0 * r * r + u * u

    @staticmethod
    def gradient(x):
        r = x[1] - x[0] * x[0]
        return [-400.0 * x[0] * r - 2.0 * (1.0 - x[0]), 200.0 * r]

    def f(self, x):
        """Evaluasi f yang dihitung."""
        self.n_f += 1
        return self.value(x)

    def grad(self, x):
        """Evaluasi gradien yang dihitung."""
        self.n_g += 1
        return self.gradient(x)
