/*
 * Plain-C ports of the two LINPACK routines (dpofa, dtrsl) used by the
 * embedded R lbfgsb code (src/lbfgsbR_core.c, F77_CALL(dpofa)/F77_CALL(dtrsl)).
 *
 * They keep the exact Fortran ABI (column-major arrays with leading
 * dimension, all scalars passed by pointer) so the existing call sites
 * compile unchanged, and they reuse the plain-C BLAS shims for ddot/daxpy
 * so the arithmetic order -- and hence bit-for-bit results -- matches the
 * original Fortran build.  This removes the gfortran dependency from the
 * extension build (notably for Windows/MSVC).
 *
 * Original sources: LINPACK (J.J. Dongarra et al.),
 *   dpofa  -- Cholesky factorization,  dsqrt backend,
 *             R-modified 2002-05-20 to add a positive-definiteness tolerance
 *             of eps = 1e-14 * |a(j,j)|.
 *   dtrsl  -- triangular solve, job 00/01/10/11.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later (LINPACK is public domain, but
 * this file is distributed as part of the package under the same license).
 */
#include <math.h>
#include <stddef.h>

/* from blas_shim.c (Fortran ABI, plain C) */
extern void daxpy_(int *n, double *da, double *dx, int *incx,
                   double *dy, int *incy);
extern double ddot_(int *n, double *dx, int *incx, double *dy,
                    int *incy);

/* Fortran column-major element access: keep array arithmetic explicit
 * below (a[(i-1) + (j-1)*lda]) rather than a macro, so the translation of
 * the original loop bodies stays line-by-line inspectable. */

void dpofa_(double *a, int *lda_in, int *n_in, int *info)
{
    int lda = *lda_in, n = *n_in, j, jm1, k;
    double t, s;
    const double eps = 1e-14;

    for (j = 1; j <= n; j++) {
        *info = j;
        s = 0.0;
        jm1 = j - 1;
        if (jm1 >= 1) {
            for (k = 1; k <= jm1; k++) {
                /* t = a(k,j) - ddot(k-1, a(1,k), 1, a(1,j), 1) */
                int km1 = k - 1, one = 1;
                const double *colk = a + (k - 1) * (size_t)lda;
                const double *colj = a + (j - 1) * (size_t)lda;
                t = a[(k - 1) + (j - 1) * (size_t)lda] - ddot_(&km1, colk, &one, colj, &one);
                t = t / a[(k - 1) + (k - 1) * (size_t)lda];
                a[(k - 1) + (j - 1) * (size_t)lda] = t;
                s += t * t;
            }
        }
        s = a[(j - 1) + (j - 1) * (size_t)lda] - s;
        /* R 2002-05-20 modification: tolerance for positive definiteness */
        if (s <= eps * fabs(a[(j - 1) + (j - 1) * (size_t)lda]))
            return;                 /* info = j */
        a[(j - 1) + (j - 1) * (size_t)lda] = sqrt(s);
    }
    *info = 0;
}

void dtrsl_(double *t, int *ldt_in, int *n_in, double *b, int *job,
            int *info)
{
    int ldt = *ldt_in, n = *n_in, kase, j, jj, one = 1;
    double temp;

    /* check for zero diagonal elements */
    {
        int i;
        for (i = 1; i <= n; i++) {
            *info = i;
            if (t[(i - 1) + (i - 1) * (size_t)ldt] == 0.0)
                return;             /* info = i, b unaltered */
        }
    }
    *info = 0;

    kase = 1;
    if (*job % 10 != 0) kase = 2;
    if ((*job % 100) / 10 != 0) kase += 2;

    switch (kase) {
    case 1:                        /* job = 00: solve t*x=b, t lower */
        b[0] = b[0] / t[0];
        if (n >= 2) {
            for (j = 2; j <= n; j++) {
                int nupd = n - j + 1;
                const double *col = t + (j - 1) + (j - 2) * (size_t)ldt; /* t(j,j-1) */
                temp = -b[j - 2];
                daxpy_(&nupd, &temp, col, &one, &b[j - 1], &one);
                b[j - 1] = b[j - 1] / t[(j - 1) + (j - 1) * (size_t)ldt];
            }
        }
        break;
    case 2:                        /* job = 01: solve t*x=b, t upper */
        b[n - 1] = b[n - 1] / t[(n - 1) + (n - 1) * (size_t)ldt];
        if (n >= 2) {
            for (jj = 2; jj <= n; jj++) {
                j = n - jj + 1;
                int len = j;
                const double *col = t + (j) * (size_t)ldt; /* t(1,j+1) */
                temp = -b[j];
                daxpy_(&len, &temp, col, &one, &b[0], &one);
                b[j - 1] = b[j - 1] / t[(j - 1) + (j - 1) * (size_t)ldt];
            }
        }
        break;
    case 3:                        /* job = 10: trans(t)*x=b, t lower */
        b[n - 1] = b[n - 1] / t[(n - 1) + (n - 1) * (size_t)ldt];
        if (n >= 2) {
            for (jj = 2; jj <= n; jj++) {
                j = n - jj + 1;
                int len = jj - 1;
                int incx = 1;
                const double *col = t + (j) + (j - 1) * (size_t)ldt; /* t(j+1,j) */
                b[j - 1] = b[j - 1] - ddot_(&len, col, &incx, &b[j], &incx);
                b[j - 1] = b[j - 1] / t[(j - 1) + (j - 1) * (size_t)ldt];
            }
        }
        break;
    case 4:                        /* job = 11: trans(t)*x=b, t upper */
        b[0] = b[0] / t[0];
        if (n >= 2) {
            for (j = 2; j <= n; j++) {
                int len = j - 1;
                int incx = 1;
                const double *col = t + (j - 1) * (size_t)ldt; /* t(1,j) */
                b[j - 1] = b[j - 1] - ddot_(&len, col, &incx, &b[0], &incx);
                b[j - 1] = b[j - 1] / t[(j - 1) + (j - 1) * (size_t)ldt];
            }
        }
        break;
    }
}
