/* shim_r.h — replaces the R-runtime bits used by lbfgsbR_core.c so the
 * kernels build standalone (no libR). Shared by C and C++ TUs.
 * GPL-2+ notice applies (contents ported from R sources). */
#ifndef OL_SHIM_R_H
#define OL_SHIM_R_H

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <float.h>

/* lbfgsb is always driven with trace=0 / iprint=-1 -> silence all prints */
#define Rprintf(...) do { } while (0)

#define R_FINITE(x) isfinite(x)
#define Rboolean int

/* F77 name mangling (gfortran: append underscore) — as R_ext/RS.h */
#define F77_CALL(x) x##_
#define F77_NAME(x) F77_CALL(x)

/* optim callback typedefs (R_ext/Applic.h) */
typedef double optimfn(int n, double *x, void *ex);
typedef void   optimgr(int n, double *x, double *gr, void *ex);

/* Linpack (dpofa.f / dtrsl.f compiled with gfortran) */
#ifdef __cplusplus
extern "C" {
#endif

void dpofa_(double *a, int *lda, int *n, int *info);
void dtrsl_(double *t, int *ldt, int *n, double *b, int *job, int *info);

/* reference-BLAS primitives (blas_shim.c) */
void daxpy_(int *n, double *da, double *dx, int *incx, double *dy, int *incy);
void dscal_(int *n, double *da, double *dx, int *incx);
double ddot_(int *n, double *dx, int *incx, double *dy, int *incy);
void dcopy_(int *n, double *dx, int *incx, double *dy, int *incy);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OL_SHIM_R_H */
