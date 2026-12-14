/* blas_shim.c — BLAS symbols used by the embedded R lbfgsb code.
 *
 * By default we do NOT define ddot_/daxpy_/dscal_/dcopy_ here: the extension
 * links -lopenblas, and the R build that produced our reference trajectory
 * resolves these symbols in the very same OpenBLAS library.  Routing our
 * L-BFGS-B internals through the identical OpenBLAS kernels keeps the
 * summation order (and bit pattern) of e.g. ddot identical to the R build.
 *
 * Define OL_NO_OPENBLAS (e.g. for the Windows/MSVC build without OpenBLAS)
 * to fall back to the plain sequential reference implementations built in
 * below; they relax parity at the ~1e-13 level downstream.
 *
 * GPL-2+ notice applies (interfaces are standard BLAS). */
#ifdef OL_NO_OPENBLAS
void daxpy_(int *n, double *da, double *dx, int *incx,
            double *dy, int *incy) {
    const int n_ = *n, ix = *incx, iy = *incy;
    const double a = *da;
    if (a == 0.0) return;
    for (int i = 0, j = 0, k = 0; i < n_; ++i, j += ix, k += iy)
        dy[k] += a * dx[j];
}

void dscal_(int *n, double *da, double *dx, int *incx) {
    const int n_ = *n, ix = *incx;
    const double a = *da;
    for (int i = 0, j = 0; i < n_; ++i, j += ix) dx[j] *= a;
}

double ddot_(int *n, double *dx, int *incx, double *dy, int *incy) {
    const int n_ = *n, ix = *incx, iy = *incy;
    double s = 0.0;
    for (int i = 0, j = 0, k = 0; i < n_; ++i, j += ix, k += iy)
        s += dx[j] * dy[k];
    return s;
}

void dcopy_(int *n, double *dx, int *incx, double *dy, int *incy) {
    const int n_ = *n, ix = *incx, iy = *incy;
    for (int i = 0, j = 0, k = 0; i < n_; ++i, j += ix, k += iy) dy[k] = dx[j];
}
#endif
