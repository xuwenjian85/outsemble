/*
 *  Minimal standalone replacement for R's src/nmath/nmath.h + Rmath.h.
 *
 *  Vendored from R 4.5.x (GPL-2+) with the R-internal plumbing removed so
 *  the mathlib sources compile as plain C inside the outrider_lite
 *  extension (no R runtime, no dynamically loaded libR).  Only the pieces
 *  needed by pnbinom_mu()/dnbinom_mu() -> bratio()/dbinom_raw() are
 *  declared here.
 *
 *  This program is free software; you can redistribute it and/or modify it
 *  under the terms of the GNU General Public License as published by the
 *  Free Software Foundation; either version 2 of the License, or (at your
 *  option) any later version.
 */
#ifndef OL_NMATH_H
#define OL_NMATH_H

#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>

#define MATHLIB_STANDALONE 1

#ifndef attribute_hidden
#define attribute_hidden
#endif

typedef int Rboolean;
#ifndef TRUE
#define TRUE 1
#define FALSE 0
#endif

/* ---- error/warning codes (nmath.h) ---------------------------------- */
#define ME_NONE		0
#define ME_DOMAIN	1
#define ME_RANGE	2
#define ME_NOCONV	4
#define ME_PRECISION	8
#define ME_UNDERFLOW	16
#define ML_VALID(x)	(!ISNAN(x))

#define REprintf(...)	do {} while (0)
#define Rprintf(...)	do {} while (0)

/* ---- constants normally from Rmath.h ------------------------------- */
/* values are the correctly-rounded doubles; system math.h may also
 * define some of them (same bits), harmless redefinition */
#define M_E		2.718281828459045235360287471353
#define M_LOG2E		1.442695040888963407359924681002
#define M_LOG10E	0.434294481903251827651128918917
#define M_LN2		0.693147180559945309417232121458
#define M_LN10		2.302585092994045684017991454684
#define M_PI		3.141592653589793238462643383280
#define M_2PI		6.283185307179586476925286766559
#define M_PI_2		1.570796326794896619231321691640
#define M_1_PI		0.318309886183790671537767526745
#define M_2_PI		0.636619772367581343075535053490
#define M_2_SQRTPI	1.128379167095512573896158903122
#define M_SQRT2		1.414213562373095048801688724210
#define M_SQRT1_2	0.707106781186547524400844362105
#define M_SQRT_3	1.732050807568877293527446341506
#define M_SQRT_32	5.656854249492380195206754896838
#define M_LOG10_2	0.301029995663981195213738894724
#define M_SQRT_PI	1.772453850905516027298167483341
#define M_1_SQRT_2PI	0.398942280401432677939946059934
#define M_SQRT_2dPI	0.797884560802865355879892119869
#define M_LN_SQRT_PI	0.572364942924700087071713675677
#define M_LN_SQRT_2PI	0.918938533204672741780329736406
#define M_LN_SQRT_PId2	0.572364942924700087071713675677
#define M_LN_2PI	1.837877066409345483560659472811
#define M_LN_3PI	2.289459771698800477607228492676
#define M_SQRT_2PI	2.506628274631000502415765284811

/* ---- limits / predicates ------------------------------------------- */
#define ML_POSINF	(1.0 / 0.0)
#define ML_NEGINF	(-1.0 / 0.0)
#define ML_NAN		(0.0 / 0.0)

#define ISNAN(x)	(isnan(x) != 0)
#define R_FINITE(x)	isfinite(x)

#ifndef HAVE_NEARBYINT
# define R_forceint(x)   nearbyint(x)
#else
# define R_forceint(x)   nearbyint(x)
#endif
#define R_nonint(x)	(fabs((x) - R_forceint(x)) > 1e-9 * fmax2(1., fabs(x)))

#define fmax2(x, y)	((x) < (y) ? (y) : (x))
#define fmin2(x, y)	((x) < (y) ? (x) : (y))

/* ---- diagnostics (silent: kernels must not print from worker threads) */
#define _(String) (String)
#define MATHLIB_WARNING(fmt, x)			do {} while (0)
#define MATHLIB_WARNING2(fmt, x, x2)		do {} while (0)
#define MATHLIB_WARNING3(fmt, x, x2, x3)	do {} while (0)
#define MATHLIB_WARNING4(fmt, x, x2, x3, x4)	do {} while (0)
#define MATHLIB_WARNING5(fmt, x, x2, x3, x4, x5)	do {} while (0)
#define MATHLIB_WARNING6(fmt, x, x2, x3, x4, x5, x6)	do {} while (0)
#define MATHLIB_ERROR(fmt, x)			do { } while (0)
#define ML_WARNING(x, s)			do { } while (0)
#define ML_WARN_return_NAN			{ MATHLIB_WARNING(ME_DOMAIN, ""); return ML_NAN; }

/* ---- mathlib entry points used across the vendored files ------------- */
double Rf_d1mach(int);
int    Rf_i1mach(int);

double lgammafn(double);
double lgammafn_sign(double, int *);
double lgammacor(double);
double lgamma1p(double);
double log1pmx(double);
double sinpi(double);
double gammafn(double);
double stirlerr(double);
double bd0(double, double);
void   ebd0(double, double, double *, double *);
double dbinom_raw(double, double, double, double, int);
double dpois_raw(double, double, int);
double pbeta(double, double, double, int, int);
double pnbinom_mu(double, double, double, int, int);
double dnbinom_mu(double, double, double, int);
double ppois(double, double, int, int);
double logspace_add(double, double);
double logspace_sub(double, double);
double chebyshev_eval(double, const double *, const int);
int    chebyshev_init(double *, int, double);
void   bratio(double, double, double, double, double *, double *, int *, int);

#endif /* OL_NMATH_H */
