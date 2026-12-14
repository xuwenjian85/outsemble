/*
 * ol_kernels.cpp — standalone R-free OUTRIDER kernels + pybind11 bindings.
 *
 * Lifted verbatim (modulo Rcpp List <-> plain C++/numpy plumbing) from the
 * OUTRIDER_fast package:
 *   - E-step:   EProblem + e_fn/e_gr + estEFastCpp body   (estEfast.cpp)
 *   - D-step:   truncLogLiklihoodD/gradientD + fitDallCpp (fastfit.cpp)
 *   - Theta:    Brent_fmin + theta_nll_fast2 + estThetaFastCpp (estEfast.cpp)
 *   - lossED:   lossEDFastCpp                              (estEfast.cpp)
 *   - lbfgsb:   R 4.x lbfgsb source (lbfgsbR_core.c), embedded L-BFGS-B
 *               driver reimplemented from embedded_lbfgsb.c
 *   - Linpack:  dpofa.f / dtrsl.f compiled with gfortran
 *   - BLAS primitives used by lbfgsb: plain C loops (shim_r.h)
 *
 * Numerics notice:
 *   - E/D/theta/lossED keep the OUTRIDER_fast "relaxed" numerics
 *     (direct NB log-lkl via lgam_ts, parallel accumulation). Verified
 *     invariant: padj ordering / aberrant calls match R OUTRIDER.
 *   - All kernels take float64 arrays; matrices are samples x genes or
 *     genes x genes (see each binding doc) — layouts documented below.
 */
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <vector>
#include <string>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <cstdlib>
#include <cstring>

#include <armadillo>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "shim_r.h"
extern "C" {
double Brent_fmin(double ax, double bx, double (*f)(double, void *),
                  void *info, double tol);
void setulb(int n, int m, double *x, double *l, double *u, int *nbd,
            double *f, double *g, double factr, double *pgtol, double *wa,
            int *iwa, char *task, int iprint, int *isave);
}

namespace py = pybind11;

static const double MIN_EXP_VALUE = -700;
static const double MAX_EXP_VALUE = 700;

/* ------------------------- thread-safe log-gamma -------------------------
 * glibc lgamma() writes the global `signgam` per call -> serializes OpenMP
 * loops. lgamma_r is reentrant and identical for our positive arguments.
 * Windows fallback: portable Lanczos log-gamma (validated <= 6e-14 abs).
 */
#ifdef _WIN32
static inline double lgam_ts(double x) {
    static const double c[9] = {
        0.99999999999980993,
        676.5203681218851,   -1259.1392167224028,
        771.32342877765313,  -176.61502916214059,
        12.507343278686905,  -0.13857109526572012,
        9.9843695780195716e-6, 1.5056327351493116e-7};
    const double lg2pi = 0.91893853320467274178;  /* log(sqrt(2*pi)) */
    if (x < 0.5) {
        const double s = std::sin(3.14159265358979323846 * x);
        return std::log(3.14159265358979323846 / std::fabs(s)) - lgam_ts(1.0 - x);
    }
    const double z = x - 1.0;
    double a = c[0];
    for (int i = 1; i <= 8; ++i) a += c[i] / (z + i);
    const double t = z + 7.5;
    return lg2pi + std::log(a) + (z + 0.5) * std::log(t) - t;
}
#else
static inline double lgam_ts(double x) { int sg; return lgamma_r(x, &sg); }
#endif

/* ---------------- elementwise passes (per-element identical) ------------- */

static void clampPass(double* y, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        double v = y[i];
        if (v < MIN_EXP_VALUE)      v = MIN_EXP_VALUE;
        else if (v > MAX_EXP_VALUE) v = MAX_EXP_VALUE;
        y[i] = v;
    }
}

/* y.each_row() += b.t():  out[i] = y[i] + b[col] */
static void addRowVec(double* y, const double* b, long long n, int nS){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        y[i] = y[i] + b[i / nS];
    }
}

static void expPass(double* out, const double* in, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) out[i] = std::exp(in[i]);
}

/* a[i] = a[i] * sf[row]  (each_col() %= sf) */
static void mulColVecInPlace(double* a, const double* sf, long long n, int nS){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        a[i] = a[i] * sf[i % nS];
    }
}

static void divPass(double* out, const double* n_, const double* d_, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) out[i] = n_[i] / d_[i];
}

static void inc1InPlace(double* a, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) a[i] = 1 + a[i];
}

static void logPass(double* out, const double* in, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) out[i] = std::log(in[i]);
}

static void addMatInPlace(double* a, const double* add, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) a[i] = a[i] + add[i];
}

static void addColVec(double* out, const double* y, const double* logsf,
                      long long n, int nS){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        out[i] = y[i] + logsf[i % nS];
    }
}

static void mulPass(double* out, const double* a, const double* b, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

static void subPass(double* out, const double* a, const double* b, long long n){
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) out[i] = a[i] - b[i];
}

/* ------------------------ numpy <-> arma helpers ------------------------- */

typedef py::array_t<double, py::array::c_style | py::array::forcecast> darr;

/* copy a 2-D float64 numpy array (any layout) into a col-major arma::mat;
 * one strided pass, OpenMP over columns. */
static arma::mat np2arma(const darr &arr, const char *name){
    if (arr.ndim() != 2)
        throw std::invalid_argument(std::string(name) + ": need 2-D array");
    const py::ssize_t r = arr.shape(0), c = arr.shape(1);
    arma::mat m((arma::uword) r, (arma::uword) c);
    const char *base = (const char*) arr.data();
    const py::ssize_t rs = arr.strides(0), cs = arr.strides(1);
#pragma omp parallel for schedule(static)
    for (py::ssize_t j = 0; j < c; ++j) {
        double *dst = m.colptr((arma::uword) j);
        const char *col = base + j * cs;
        for (py::ssize_t i = 0; i < r; ++i)
            dst[i] = *(const double*)(col + i * rs);
    }
    return m;
}

static arma::vec np2armav(const darr &arr, const char *name){
    if (arr.ndim() != 1)
        throw std::invalid_argument(std::string(name) + ": need 1-D array");
    const py::ssize_t n = arr.shape(0);
    arma::vec v((arma::uword) n);
    std::memcpy(v.memptr(), arr.data(), sizeof(double) * (size_t) n);
    return v;
}

static py::array_t<double> arma2np(const arma::mat &m){
    py::ssize_t shp[2] = {(py::ssize_t) m.n_rows, (py::ssize_t) m.n_cols};
    py::array_t<double> out(shp);
    auto buf = out.mutable_unchecked<2>();
    const double *src = m.memptr();
#pragma omp parallel for schedule(static)
    for (py::ssize_t i = 0; i < shp[0]; ++i)
        for (py::ssize_t j = 0; j < shp[1]; ++j)
            buf(i, j) = *(src + (py::ssize_t) i + j * shp[0]);
    return out;
}

static py::array_t<double> v2np(const std::vector<double> &v){
    py::ssize_t shp[1] = {(py::ssize_t) v.size()};
    py::array_t<double> out(shp);
    std::memcpy(out.mutable_data(), v.data(), sizeof(double) * v.size());
    return out;
}

static py::array_t<int> iv2np(const std::vector<int> &v){
    py::ssize_t shp[1] = {(py::ssize_t) v.size()};
    py::array_t<int> out(shp);
    std::memcpy(out.mutable_data(), v.data(), sizeof(int) * v.size());
    return out;
}

/* --------------------------- E-step (updateE) ---------------------------- */

struct EProblem {
    const arma::mat *D;      /* genes x q        */
    const arma::mat *x;      /* samples x genes  */
    const arma::mat *k;      /* samples x genes  */
    const arma::mat *mask;   /* samples x genes  */
    const arma::vec *b;      /* genes            */
    const arma::vec *sf;     /* samples          */
    const arma::vec *theta;  /* genes            */
    const arma::vec *thetaC; /* samples          */
    int nS = 0, nG = 0, q = 0;
    long long N = 0;
    double maskSum = 0.0;

    arma::vec logsf;
    arma::mat thetaMat;      /* nS x nG = thetaC * theta.t() */
    arma::mat kpt;           /* k + thetaMat */
    arma::mat kMask;         /* k % mask */
    arma::mat gradT1;        /* x.t() * (kMask * D), genes x q */

    bool haveCache = false;
    std::vector<double> lastX;
    arma::mat ycl, kt2, kt;
    arma::mat aScr, ypl, t1, dlog, t2, subt, masked;
};

static bool cacheValid(EProblem *p, const double *ex, int n){
    return p->haveCache && p->lastX.size() == (size_t) n &&
           std::memcmp(p->lastX.data(), ex, sizeof(double) * (size_t) n) == 0;
}

/* E-step eval-sequence dump (OLDBG_ESEQ): f per e_fn call, full gradient per
 * e_gr call, intermediates "C" lines, appended to /tmp/eseq_my.txt. */
/* arch-identical plain sum for checksums (no vectorization) */
__attribute__((optimize("O0"))) static double plain_sum(const double *a, long long n) {
    double s = 0.0;
    for (long long i = 0; i < n; ++i) s += a[i];
    return s;
}

static bool ol_eseq_dbg() {
    static int d = -2;
    if (d == -2) { const char *e = getenv("OLDBG_ESEQ"); d = e && atoi(e) ? 1 : 0; }
    return d != 0;
}
static FILE *ol_eseq_file() {
    static FILE *f = nullptr;
    if (!f) f = fopen("/tmp/eseq_my.txt", "wt");
    return f;
}

static void computeShared(EProblem *p, const double *ex){
    const long long N = p->N;
    const int nS = p->nS;

    arma::mat Evw(const_cast<double*>(ex), p->nG, p->q, false, true);

    p->ycl = *(p->x) * Evw * p->D->t();
    addRowVec(p->ycl.memptr(), p->b->memptr(), N, nS);
    static int esdump_first_ = 1;
    if (esdump_first_ && ol_eseq_dbg()) {
        esdump_first_ = 0;
        FILE *fd_ = fopen("/tmp/eseq_full_my.txt", "wt");
        if (fd_) {
            arma::mat Htmp = (*p->x) * Evw;
            fprintf(fd_, "NH %zu N %lld E %zu\n", Htmp.n_elem, N, Evw.n_elem);
            for (unsigned long long j_ = 0; j_ < Evw.n_elem; ++j_) fprintf(fd_, "E %.17g\n", ex[j_]);
            for (unsigned long long j_ = 0; j_ < Htmp.n_elem;    ++j_) fprintf(fd_, "H %.17g\n", Htmp.memptr()[j_]);
            for (long long j_ = 0; j_ < N; ++j_) fprintf(fd_, "Y %.17g\n", p->ycl.memptr()[j_]);
            fclose(fd_);
        }
    }
    clampPass(p->ycl.memptr(), N);

    p->kt2.set_size(nS, p->nG);
    expPass(p->kt2.memptr(), p->ycl.memptr(), N);
    mulColVecInPlace(p->kt2.memptr(), p->sf->memptr(), N, nS);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C kt2 %.17g\n", plain_sum(p->kt2.memptr(), N)); fflush(fp_); } }

    p->aScr.set_size(nS, p->nG);
    divPass(p->aScr.memptr(), p->thetaMat.memptr(), p->kt2.memptr(), N);
    inc1InPlace(p->aScr.memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C aScr %.17g\n", plain_sum(p->aScr.memptr(), N)); fflush(fp_); } }

    p->kt.set_size(nS, p->nG);
    divPass(p->kt.memptr(), p->kpt.memptr(), p->aScr.memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C kt %.17g\n", plain_sum(p->kt.memptr(), N)); fflush(fp_); } }
}

static double e_fn(int n, double *ex, void *exd){
    EProblem *p = (EProblem*) exd;
    const long long N = p->N;
    const int nS = p->nS;

    computeShared(p, ex);

    p->ypl.set_size(nS, p->nG);
    addColVec(p->ypl.memptr(), p->ycl.memptr(), p->logsf.memptr(), N, nS);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C yplA %.17g\n", plain_sum(p->ypl.memptr(), N)); fflush(fp_); } }

    p->t1.set_size(nS, p->nG);
    mulPass(p->t1.memptr(), p->k->memptr(), p->ypl.memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C t1 %.17g\n", plain_sum(p->t1.memptr(), N)); fflush(fp_); } }

    p->dlog.set_size(nS, p->nG);
    logPass(p->dlog.memptr(), p->aScr.memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C dlog %.17g\n", plain_sum(p->dlog.memptr(), N)); fflush(fp_); } }

    addMatInPlace(p->ypl.memptr(), p->dlog.memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C yplB %.17g\n", plain_sum(p->ypl.memptr(), N)); fflush(fp_); } }

    p->t2.set_size(nS, p->nG);
    mulPass(p->t2.memptr(), p->kpt.memptr(), p->ypl.memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C t2 %.17g\n", plain_sum(p->t2.memptr(), N)); fflush(fp_); } }

    p->subt.set_size(nS, p->nG);
    subPass(p->subt.memptr(), p->t1.memptr(), p->t2.memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C subt %.17g\n", plain_sum(p->subt.memptr(), N)); fflush(fp_); } }

    p->masked.set_size(nS, p->nG);
    mulPass(p->masked.memptr(), p->subt.memptr(), p->mask->memptr(), N);
    if (ol_eseq_dbg()) { FILE *fp_ = ol_eseq_file(); if (fp_) { fprintf(fp_, "C mskd %.17g\n", plain_sum(p->masked.memptr(), N)); fflush(fp_); } }

    double ll = arma::accu(p->masked) / p->maskSum;
    p->lastX.assign(ex, ex + n);
    p->haveCache = true;
    const double f = -ll;
    if (ol_eseq_dbg()) {
        FILE *fp = ol_eseq_file();
        if (fp) { fprintf(fp, "F %.17g\n", f); fflush(fp); }
    }
    return f;
}

static void e_gr(int n, double *ex, double *gr, void *exd){
    EProblem *p = (EProblem*) exd;

    if (!cacheValid(p, ex, n))
        computeShared(p, ex);

    const long long N = p->N;
    p->masked.set_size(p->nS, p->nG);
    mulPass(p->masked.memptr(), p->kt.memptr(), p->mask->memptr(), N);

    arma::mat t3 = p->x->t() * (p->masked * (*p->D));

    const double *t1 = p->gradT1.memptr();
    const arma::uword nE = t3.n_elem;
#pragma omp parallel for schedule(static)
    for (arma::uword i = 0; i < nE; ++i) {
        gr[i] = (-t1[i] + t3[i]) / p->maskSum;
    }
    if (ol_eseq_dbg()) {
        FILE *fp = ol_eseq_file();
        if (fp) {
            fprintf(fp, "G %.17g", gr[0]);
            for (int i = 1; i < n; ++i) fprintf(fp, " %.17g", gr[i]);
            fprintf(fp, "\n");
            fflush(fp);
        }
    }
    (void)N;
    p->haveCache = false;
}

/* ------------------- theta step: fast variant v2 ------------------------- */

struct TCProblem2 {
    const double *k, *m, *tc, *lg1;
    const unsigned char *msk;
    int n;
};

static double theta_nll_fast2(double t, void *ex_){
    TCProblem2 *p = (TCProblem2*) ex_;
    double s = 0.0;
    for (int i = 0; i < p->n; ++i) {
        if (!p->msk[i]) continue;
        const double size = t * p->tc[i];
        const double km   = p->k[i];
        const double m    = p->m[i];
        const double sMu  = size + m;
        s += lgam_ts(km + size) - p->lg1[i] - lgam_ts(size)
           + size * std::log(size / sMu)
           + km * (std::log(m) - std::log(sMu));
    }
    return -s;
}

/* ------------------------- lossED fast kernel ---------------------------- */

static double lossEDFast(const arma::mat &k, const arma::mat &yexp,
                         const arma::mat &th){
    const arma::uword nS = k.n_rows, nG = k.n_cols;
    const long long N = (long long) nS * (long long) nG;
    std::vector<double> buf((size_t) N);
    const double *kM = k.memptr(), *yM = yexp.memptr(), *tM = th.memptr();
#pragma omp parallel for schedule(static)
    for (long long j = 0; j < (long long) nS; ++j) {
        const long long base = j * (long long) nG;
        for (long long g = 0; g < (long long) nG; ++g) {
            const long long i = base + g;
            const double size = tM[i];
            const double km   = kM[i];
            const double m    = yM[i];
            const double sMu  = size + m;
            buf[(size_t) i] = lgam_ts(km + size) - lgam_ts(km + 1.0)
                            - lgam_ts(size) + size * std::log(size / sMu)
                            + km * (std::log(m) - std::log(sMu));
        }
    }
    double s = 0.0;
#pragma omp parallel for schedule(static) reduction(+:s)
    for (long long i = 0; i < (long long) N; ++i) s += buf[(size_t) i];
    return -s / (double) N;
}

/* ============================ D-step ==================================== */

static arma::vec colMeans(const arma::mat X){
    return arma::vectorise(arma::sum(X, 0)) / X.n_rows;
}

static double truncLogLiklihoodD(arma::vec par, arma::mat H, arma::vec k,
                                 arma::vec sf, arma::vec exclusionMask,
                                 double theta, arma::vec thetaC){
    double b, ll;
    arma::vec d, y, t1, t2;

    arma::uvec idx = arma::find(exclusionMask == 1);
    k = k.elem(idx);
    sf = sf.elem(idx);
    H = H.rows(idx);
    thetaC = thetaC.elem(idx);

    b = par.at(0);
    d = par.subvec(1, par.n_elem - 1);
    arma::vec thetaVec = theta * thetaC;

    y = H * d + b;
    /* checkRangeForExp */
    for (arma::uword i = 0; i < y.n_elem; ++i) {
        if (y[i] < MIN_EXP_VALUE)      y[i] = MIN_EXP_VALUE;
        else if (y[i] > MAX_EXP_VALUE) y[i] = MAX_EXP_VALUE;
    }

    t1 = k % (arma::log(sf) + y);
    t2 = (k + thetaVec) % (arma::log(sf) + y +
                           arma::log(1 + thetaVec / (sf % arma::exp(y))));

    ll = arma::accu(t1 - t2) / k.n_elem;
    return arma::as_scalar(-ll);
}

static arma::vec gradientD(arma::vec par, arma::mat H, arma::vec k,
                           arma::vec sf, arma::vec exclusionMask,
                           double theta, arma::vec thetaC){
    double b;
    arma::vec d, y, yexp, kt, t1, t2, dd, db;

    arma::uvec idx = arma::find(exclusionMask == 1);
    k = k.elem(idx);
    sf = sf.elem(idx);
    H = H.rows(idx);
    thetaC = thetaC.elem(idx);

    b = par.at(0);
    d = par.subvec(1, par.n_elem - 1);
    arma::vec thetaVec = theta * thetaC;

    y = H * d + b;
    for (arma::uword i = 0; i < y.n_elem; ++i) {
        if (y[i] < MIN_EXP_VALUE)      y[i] = MIN_EXP_VALUE;
        else if (y[i] > MAX_EXP_VALUE) y[i] = MAX_EXP_VALUE;
    }
    yexp = arma::exp(y);

    t1 = colMeans(k % H.each_col());

    kt = (k + thetaVec) / (1 + thetaVec / (sf % yexp));
    t2 = colMeans(kt % H.each_col());

    db = arma::vec(1);
    db[0] = arma::accu(kt - k) / k.n_elem;
    dd = t2 - t1;

    arma::mat ans = arma::join_cols(db, dd);
    return ans.col(0);
}

struct DProblem {
    const arma::mat *H;
    const arma::vec *kCol;
    const arma::vec *sfV;
    const arma::vec *maskV;
    double theta;
    const arma::vec *thetaCV;
    int gene;                /* for OLDBG_DSEQ dump */
};

/* eval-sequence dump (bit-hunt aid): when OLDBG_GENE is set, d_fn/d_gr on
 * that gene append exact 17-digit doubles to /tmp/dseq_my.txt */
static int ol_dbg_gene() {
    static int g = -2;
    if (g == -2) { const char *e = getenv("OLDBG_GENE"); g = e ? atoi(e) : -1; }
    return g;
}
static FILE *ol_dbg_file() {
    static FILE *f = nullptr;
    if (!f) f = fopen("/tmp/dseq_my.txt", "wt");
    return f;
}
static void ol_dbg_line(double v, int n, const double *g) {
    FILE *fp = ol_dbg_file();
    if (!fp) return;
    fprintf(fp, "%.17g", v);
    for (int i = 0; i < n; ++i) fprintf(fp, " %.17g", g[i]);
    fprintf(fp, "\n");
    fflush(fp);
}

static double d_fn(int n, double *x, void *ex){
    DProblem *p = (DProblem*) ex;
    arma::vec par(n);
    for (int i = 0; i < n; i++) par[i] = x[i];
    double v = truncLogLiklihoodD(par, *(p->H), *(p->kCol), *(p->sfV),
                              *(p->maskV), p->theta, *(p->thetaCV));
    if (p->gene == ol_dbg_gene()) ol_dbg_line(v, n, x);
    return v;
}

static void d_gr(int n, double *x, double *gr, void *ex){
    DProblem *p = (DProblem*) ex;
    arma::vec par(n);
    for (int i = 0; i < n; i++) par[i] = x[i];
    arma::vec g = gradientD(par, *(p->H), *(p->kCol), *(p->sfV),
                            *(p->maskV), p->theta, *(p->thetaCV));
    for (int i = 0; i < n; i++) gr[i] = g[i];
    if (p->gene == ol_dbg_gene()) ol_dbg_line(g[0], n, g.memptr());
}

/* ---------------- embedded L-BFGS-B driver ------------------------------- */

static void ol_lbfgsb(int n, int m, double *x, double *l, double *u, int *nbd,
                      double *Fmin, optimfn fminfn, optimgr fmingr, int *fail,
                      void *ex, double factr, double pgtol,
                      int *fncount, int *grcount, int maxit){
    char task[64];
    char msg[64];
    double f = 0, *g, *wa;
    int tr = -1, iter = 0, *iwa, isave[21];
    isave[12] = 0;

    if (n == 0) {
        *fncount = 1; *grcount = 0;
        *Fmin = fminfn(n, u, ex);
        *fail = 0;
        return;
    }
    *fail = 0;
    g  = (double *) malloc(n * sizeof(double));
    wa = (double *) calloc((size_t)(2*m*n + 4*n + 11*m*m + 8*m), sizeof(double));
    iwa = (int *) malloc(3*n * sizeof(int));
    if (!g || !wa || !iwa) { *fail = 52;
        free(g); free(wa); free(iwa); return; }
    strcpy(task, "START");
    while (1) {
        setulb(n, m, x, l, u, nbd, &f, g, factr, &pgtol, wa, iwa, task,
               tr, isave);
        if (strncmp(task, "FG", 2) == 0) {
            f = fminfn(n, x, ex);
            if (!std::isfinite(f)) { *fail = 53; break; }
            fmingr(n, x, g, ex);
        } else if (strncmp(task, "NEW_X", 5) == 0) {
            iter++;
            if (iter > maxit) { *fail = 1; break; }
        } else if (strncmp(task, "WARN", 4) == 0) {
            *fail = 51; break;
        } else if (strncmp(task, "CONV", 4) == 0) {
            break;
        } else if (strncmp(task, "ERROR", 5) == 0) {
            *fail = 52; break;
        } else {
            *fail = 52; break;
        }
    }
    (void) msg; (void) tr;
    *Fmin = f;
    *fncount = *grcount = isave[12];
    free(g); free(wa); free(iwa);
}

/* ============================ bindings ================================== */

/* est_theta(cts genes x S, mu genes x S, mask genes x S, thetaC (S,), ...)
 * -> dict(theta=(G,), fail=(G,))                                        */
static py::dict est_theta(const darr &cts, const darr &mu, const darr &mask,
                          const darr &thetaC, double lower, double upper,
                          double tol, int nThreads){
    const arma::mat ctsM   = np2arma(cts, "cts");    /* genes x samples */
    const arma::mat muM    = np2arma(mu, "mu");
    const arma::mat maskM  = np2arma(mask, "mask");
    const arma::vec tcV    = np2armav(thetaC, "thetaC");

    const long long nG = (long long) ctsM.n_rows;
    const long long nS = (long long) ctsM.n_cols;
    const long long N  = nS * nG;
    if ((long long) muM.n_elem != N || (long long) maskM.n_elem != N)
        throw std::invalid_argument("est_theta: cts/mu/mask shape mismatch");

#ifdef _OPENMP
    if (nThreads > 0) omp_set_num_threads(nThreads);
#endif

    arma::mat lg1mask;                /* (unused) placeholder removed */
    std::vector<double>   kFlat((size_t) N), muFlat((size_t) N),
                          lg1Flat((size_t) N);
    std::vector<unsigned char> mskFlat((size_t) N);

    const double *ctsP = ctsM.memptr(), *muP = muM.memptr();
    const double *maskP = maskM.memptr();
#pragma omp parallel for schedule(static)
    for (long long g = 0; g < nG; ++g) {
        double *kd = kFlat.data() + g*nS;
        double *md = muFlat.data() + g*nS;
        double *ld = lg1Flat.data() + g*nS;
        unsigned char *ms = mskFlat.data() + g*nS;
        for (long long j = 0; j < nS; ++j) {
            const double ki = ctsP[j*nG + g];
            kd[j] = ki;
            md[j] = muP[j*nG + g];
            ld[j] = lgam_ts(ki + 1.0);
            ms[j] = maskP[j*nG + g] > 0.5 ? 1 : 0;
        }
    }

    std::vector<double> th((size_t) nG);
    std::vector<int>    failv((size_t) nG, 0);
    const double *tc = tcV.memptr();
    const double rng0 = lower, rng1 = upper;
#pragma omp parallel firstprivate(rng0, rng1, tol)
{
#pragma omp for schedule(dynamic, 16)
    for (long long g = 0; g < nG; ++g) {
        TCProblem2 pr;
        pr.k  = kFlat.data() + g*nS;
        pr.m  = muFlat.data() + g*nS;
        pr.lg1 = lg1Flat.data() + g*nS;
        pr.msk = mskFlat.data() + g*nS;
        pr.tc = tc;
        pr.n  = (int) nS;
        int nm = 0;
        for (int j2 = 0; j2 < pr.n; ++j2) nm += pr.msk[j2];
        if (nm == 0) { th[(size_t) g] = rng1; failv[(size_t) g] = 1; continue; }
        th[(size_t) g] = Brent_fmin(rng0, rng1, theta_nll_fast2, &pr, tol);
    }
}
    py::dict out;
    out["theta"] = v2np(th);
    out["fail"]  = iv2np(failv);
    return out;
}
/* h_mat(x S x G, E G x q) -> S x q   (bitwise port of R's x(ods) %*% E(ods)) */
static py::array h_mat(const darr &x, const darr &E){
    arma::mat xm = np2arma(x, "x");   /* samples x genes */
    arma::mat Em = np2arma(E, "E");   /* genes x q */
    if (xm.n_cols != Em.n_rows)
        throw std::invalid_argument("h_mat: shape mismatch");
    arma::mat h = xm * Em;
    return arma2np(h);
}

/* predict_c(x S x G, E G x q, D G x q, b (G,), sf (S,)) -> S x G
 * Bitwise port of R OUTRIDER_fast predictMatC (loss_n_gradient_functions.cpp):
 *   y = x * E * D.t();  y.each_row() += b.t();  clamp(y);  c = arma::exp(y);
 *   c.each_col() %= sf;                                                    */
static py::array predict_c(const darr &x, const darr &E, const darr &D,
                           const darr &b, const darr &sf){
    if (x.ndim() != 2)
        throw std::invalid_argument("predict_c: x must be 2-D");
    arma::mat xm  = np2arma(x, "x");            /* samples x genes, C->cm copy */
    arma::mat Em  = np2arma(E, "E");            /* genes x q */
    arma::mat Dm  = np2arma(D, "D");            /* genes x q */
    arma::vec bv  = np2armav(b, "b");
    arma::vec sfv = np2armav(sf, "sf");
    if (Em.n_cols != Dm.n_cols || xm.n_cols != Em.n_rows ||
        (size_t) bv.n_elem != Dm.n_rows || (size_t) sfv.n_elem != xm.n_rows)
        throw std::invalid_argument("predict_c: shape mismatch");

    arma::mat y = xm * Em * Dm.t();
    addRowVec(y.memptr(), bv.memptr(), y.n_elem, (int) y.n_rows);
    clampPass(y.memptr(), y.n_elem);
    arma::mat c = arma::exp(y);
    mulColVecInPlace(c.memptr(), sfv.memptr(), c.n_elem, (int) c.n_rows);
    return arma2np(c);
}

/* loss_ed(k S x G, y_exp S x G, theta_mat S x G, nthreads) -> float */
static double loss_ed(const darr &k, const darr &yexp, const darr &thetaMat,
                      int nThreads){
    arma::mat kM  = np2arma(k, "k");
    arma::mat yM  = np2arma(yexp, "y_exp");
    arma::mat tM  = np2arma(thetaMat, "theta_mat");
    if (kM.n_elem != yM.n_elem || kM.n_elem != tM.n_elem)
        throw std::invalid_argument("loss_ed: shape mismatch");
#ifdef _OPENMP
    if (nThreads > 0) omp_set_num_threads(nThreads);
#endif
    return lossEDFast(kM, yM, tM);
}

/* fit_d_all(k S x G, H S x q, D0 G x q, b0 (G,), sf (S,), mask G x S,
 * theta (G,), thetaC (S,), bounds/controls, nthreads)
 * -> dict(par=Gx(q+1), value=(G,), fail=(G,), fn=(G,), gr=(G,))          */
static py::dict fit_d_all(const darr &k, const darr &H, const darr &D0,
                          const darr &b0, const darr &sf, const darr &mask,
                          const darr &theta, const darr &thetaC,
                          double lb, double ub, int maxit, int lmm,
                          double factr, double pgtol, int nThreads){
    const arma::mat kk    = np2arma(k, "k");      /* samples x genes */
    const arma::mat Hmat  = np2arma(H, "H");      /* samples x q */
    const arma::mat D0m   = np2arma(D0, "D0");    /* genes x q */
    const arma::vec b0v   = np2armav(b0, "b0");
    const arma::vec sfv   = np2armav(sf, "sf");
    const arma::mat maskM = np2arma(mask, "mask");/* genes x samples */
    const arma::vec thv   = np2armav(theta, "theta");
    const arma::vec tcV   = np2armav(thetaC, "thetaC");

    const int nGenes = (int) kk.n_cols;
    const int n = 1 + (int) D0m.n_cols;
    if ((int) b0v.n_elem != nGenes || (int) thv.n_elem != nGenes ||
        (int) maskM.n_rows != nGenes)
        throw std::invalid_argument("fit_d_all: shape mismatch");

    arma::mat  parMat(nGenes, n, arma::fill::zeros);
    arma::vec  fval(nGenes, arma::fill::zeros);
    arma::ivec failA(nGenes, arma::fill::zeros);
    arma::ivec fCnt(nGenes, arma::fill::zeros), gCnt(nGenes, arma::fill::zeros);

#ifdef _OPENMP
    if (nThreads > 0) omp_set_num_threads(nThreads);
#pragma omp parallel firstprivate(lb, ub, n, maxit, lmm, factr, pgtol)
#endif
{
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
    for (int g = 0; g < nGenes; ++g) {
        arma::vec pari(n);
        pari[0] = b0v[g];
        for (int j = 1; j < n; ++j) pari[j] = D0m(g, j-1);

        arma::vec kCol    = kk.col(g);
        arma::vec maskRow = maskM.row(g).t();

        DProblem prob;
        prob.H = &Hmat; prob.kCol = &kCol; prob.sfV = &sfv;
        prob.maskV = &maskRow; prob.theta = thv[g]; prob.thetaCV = &tcV;
        prob.gene = g;

        std::vector<double> x(n), l(n, lb), u(n, ub);
        for (int i = 0; i < n; ++i) x[i] = pari[i];
        std::vector<int> nbd(n, 2);

        double fv = 0.0;
        int fnc = 0, grc = 0, fl = 0;
        ol_lbfgsb(n, lmm, x.data(), l.data(), u.data(), nbd.data(),
                  &fv, d_fn, d_gr, &fl, (void*) &prob,
                  factr, pgtol, &fnc, &grc, maxit);

        for (int i = 0; i < n; ++i) parMat(g, i) = x[i];
        fval[g] = fv;
        failA[g] = fl;
        fCnt[g] = fnc;
        gCnt[g] = grc;
    }
}
    py::dict out;
    out["par"]   = arma2np(parMat);
    out["value"] = v2np(std::vector<double>(fval.begin(), fval.end()));
    out["fail"]  = iv2np(std::vector<int>(failA.begin(), failA.end()));
    out["fn"]    = iv2np(std::vector<int>(fCnt.begin(), fCnt.end()));
    out["gr"]    = iv2np(std::vector<int>(gCnt.begin(), gCnt.end()));
    return out;
}

/* est_e(E G x q, D G x q, k S x G, b (G,), x S x G, sf (S,), theta (G,),
 * mask S x G, thetaC (S,), bounds/controls, nthreads)
 * -> dict(E=Gxq, value=double, convergence=int, fn=int, gr=int)          */
static py::dict est_e(const darr &E0, const darr &D_, const darr &k,
                      const darr &b, const darr &x, const darr &sf,
                      const darr &theta, const darr &mask, const darr &thetaC,
                      double lb, double ub, int maxit, int lmm,
                      double factr, double pgtol, int nThreads){
    const arma::mat Dm    = np2arma(D_, "D");     /* genes x q */
    const arma::mat km    = np2arma(k, "k");      /* samples x genes */
    const arma::mat Em    = np2arma(E0, "E");     /* genes x q */
    const arma::vec bv    = np2armav(b, "b");
    const arma::mat xm    = np2arma(x, "x");      /* samples x genes */
    const arma::vec sfv   = np2armav(sf, "sf");
    const arma::vec thv   = np2armav(theta, "theta");
    const arma::mat maskM = np2arma(mask, "mask");/* samples x genes */
    const arma::vec tcV   = np2armav(thetaC, "thetaC");

    EProblem p;
    p.D = &Dm; p.x = &xm; p.k = &km; p.mask = &maskM;
    p.b = &bv; p.sf = &sfv; p.theta = &thv; p.thetaC = &tcV;
    p.nS = (int) xm.n_rows;
    p.nG = (int) xm.n_cols;
    p.q  = (int) Dm.n_cols;
    p.N  = (long long) p.nS * (long long) p.nG;
    p.maskSum = arma::accu(maskM);

    p.logsf = arma::log(sfv);
    p.thetaMat = tcV * thv.t();
    p.kpt      = km + p.thetaMat;
    p.kMask    = km % maskM;
    p.gradT1   = xm.t() * (p.kMask * Dm);

    const int n = (int) Em.n_elem;    /* nG * q */
    std::vector<double> xx(Em.memptr(), Em.memptr() + n);
    if (getenv("OLDBG_ESEQ")) {
        fprintf(stderr, "DBG-ESTE nG=%d q=%d n=%d Em(0,0)..: %.17g %.17g %.17g %.17g | xx[0..3]: %.17g %.17g %.17g %.17g\n",
                p.nG, p.q, n, Em(0,0), Em(1,0), Em(0,1), Em(1,1), xx[0], xx[1], xx[2], xx[3]);
        fflush(stderr);
    }
    std::vector<double> l(n, lb), u(n, ub);
    std::vector<int>    nbd(n, 2);

    double fv = 0.0;
    int fl = 0, fnc = 0, grc = 0;
#ifdef _OPENMP
    if (nThreads > 0) omp_set_num_threads(nThreads);
#endif
    ol_lbfgsb(n, lmm, xx.data(), l.data(), u.data(), nbd.data(),
              &fv, e_fn, e_gr, &fl, (void*) &p,
              factr, pgtol, &fnc, &grc, maxit);

    py::dict out;
    arma::mat Er(p.nG, p.q);
    std::memcpy(Er.memptr(), xx.data(), sizeof(double) * (size_t) n);
    out["E"] = arma2np(Er);
    out["value"] = fv;
    out["convergence"] = fl;
    out["fn"] = fnc;
    out["gr"] = grc;
    return out;
}

/* ---- init transforms: bit-exact ports of the R accessors --------------
 * (R's log is glibc log; base R rowMeans/colMeans accumulate ascending;
 * R median of an even-length set = mean of the two middle values).       */

/* base-R rowMeans/colMeans accumulate in long double (summary.c LDOUBLE). */
static double ol_rowmean_ld(const arma::mat &K, arma::uword g, arma::uword S,
                            double (*f)(double)){
    long double s = 0.0L;
    for (arma::uword j = 0; j < S; ++j) s += (long double) f(K(g, j));
    return (double) (s / (long double) S);
}

/* estimateSizeFactors.OUTRIDER -> size factors (S,) */
static py::array_t<double> init_sf(const darr &cts){
    const arma::mat K = np2arma(cts, "cts");       /* genes x samples */
    const arma::uword G = K.n_rows, S = K.n_cols;
    arma::vec lgm(G, arma::fill::zeros);
    for (arma::uword g = 0; g < G; ++g)
        lgm[g] = ol_rowmean_ld(K, g, S, [](double v){ return std::log(v); });
    py::array_t<double> out((py::ssize_t) S);
    double *o = out.mutable_data();
    for (arma::uword s = 0; s < S; ++s) {
        const double *col = K.colptr(s);
        std::vector<double> v;  v.reserve(S);
        for (arma::uword g = 0; g < G; ++g)
            if (std::isfinite(lgm[g]) && col[g] > 0.0)
                v.push_back(std::log(col[g]) - lgm[g]);
        std::sort(v.begin(), v.end());
        double med;
        const size_t n = v.size();
        if (n == 0)  med = 0.0;
        else if (n & 1) med = v[n / 2];
        else        med = (v[n / 2 - 1] + v[n / 2]) / 2.0;
        o[s] = std::exp(med);
    }
    return out;
}

/* b init: rowMeans(log(counts + 1)) -> (G,) */
static py::array_t<double> init_b(const darr &cts){
    const arma::mat K = np2arma(cts, "cts");
    const arma::uword G = K.n_rows, S = K.n_cols;
    arma::vec b(G, arma::fill::zeros);
    for (arma::uword g = 0; g < G; ++g) {
        long double s = 0.0L;
        for (arma::uword j = 0; j < S; ++j) s += (long double) std::log(K(g, j) + 1.0);
        b[g] = (double) (s / (long double) S);
    }
    py::array_t<double> out((py::ssize_t) G);
    std::memcpy(out.mutable_data(), b.memptr(), sizeof(double) * (size_t) G);
    return out;
}

/* x accessor: k=t(counts) is S x G; x0 = log((1+k)/sf); b = colMeans(x0);
 * x = t(t(x0) - b)  ->  S x G */
static py::array_t<double> init_x(const darr &cts, const darr &sfa){
    const arma::mat K = np2arma(cts, "cts");       /* genes x samples */
    const arma::vec sf = np2armav(sfa, "sf");      /* (S,) */
    const arma::uword G = K.n_rows, S = K.n_cols;
    arma::mat x0(S, G);                            /* t(counts): S x G */
    for (arma::uword g = 0; g < G; ++g)
        for (arma::uword j = 0; j < S; ++j)
            x0(j, g) = std::log((K(g, j) + 1.0) / sf[j]);
    arma::vec b(G, arma::fill::zeros);             /* colMeans(x0): per gene */
    for (arma::uword g = 0; g < G; ++g) {
        long double s = 0.0L;
        for (arma::uword j = 0; j < S; ++j) s += (long double) x0(j, g);
        b[g] = (double) (s / (long double) S);
    }
    for (arma::uword g = 0; g < G; ++g)
        for (arma::uword j = 0; j < S; ++j)
            x0(j, g) -= b[g];
    return arma2np(x0);                            /* S x G */
}

/* --------------------- pca init: bit-exact R replica ---------------------
 * R chain: pcaMethods::pca(x0) -> prep(center=TRUE -> colMeans(x0), scale
 * "none") -> svdPca -> prcomp(xc, center=FALSE, scale.=FALSE) -> svd(xc,
 * nu=0, nv=min(n,p)) -> La.svd -> dgesdd (Lapack.c La_svd):
 *   dgesdd(jobz='S', m=nrow(xc), n=ncol(xc), a=xc col-major, lda=m,
 *          s[min(m,n)], u(m x min) ldu=m, vt(min x n) ldvt=min,
 *          work: lwork=-1 query then real call, iwork=8*min(m,n))
 * loadings = t(vt[0:q]) -> (ncol x q).  R's colMeans accumulates in long
 * double (summary.c), sequentially over rows; replicated 1:1 below.
 * The R build on this box links the SAME openblas file this module links
 * (md5-verified), so the dgesdd bits match the R reference exactly.
 * Thread-count-invariant: dgesdd output was verified bitwise identical for
 * OPENBLAS_NUM_THREADS in {1,2,8,16,32,64}.
 */
extern "C" void dgesdd_(const char*, int*, int*, double*, int*, double*,
                        double*, int*, double*, int*, double*, int*, int*,
                        int*, size_t);

static arma::vec colmeans_ld(const arma::mat &X){
    const arma::uword S = X.n_rows, G = X.n_cols;
    arma::vec c(G, arma::fill::zeros);
    for (arma::uword g = 0; g < G; ++g) {
        long double s = 0.0L;
        const double *col = X.colptr(g);
        for (arma::uword j = 0; j < S; ++j) s += (long double) col[j];
        c[g] = (double) (s / (long double) S);
    }
    return c;
}

static py::array_t<double> pca_loadings(const darr &xa, py::ssize_t q){
    arma::mat X = np2arma(xa, "x");             /* S x G */
    const arma::uword m = X.n_rows, n = X.n_cols;
    const arma::uword mn = (m < n) ? m : n;
    if (q <= 0 || (arma::uword) q > mn)
        throw std::invalid_argument("pca_loadings: q out of range");
    arma::vec cen = colmeans_ld(X);
    for (arma::uword g = 0; g < n; ++g) {       /* sweep(x, 2, cen, "-") */
        double *col = X.colptr(g);
        const double cc = cen[g];
        for (arma::uword j = 0; j < m; ++j) col[j] -= cc;
    }
    arma::mat U(m, mn, arma::fill::zeros);
    arma::mat VT(mn, n, arma::fill::zeros);
    arma::vec  S(mn, arma::fill::zeros);
    int mm = (int) m, nn = (int) n, mnn = (int) mn, lda = (int) m;
    char jobz = 'S';
    int lwork = -1, info = 0;
    double tmp = 0.0;
    std::vector<int> iwork(8 * (size_t) mnn);
    dgesdd_(&jobz, &mm, &nn, X.memptr(), &lda, S.memptr(), U.memptr(), &lda,
            VT.memptr(), &mnn, &tmp, &lwork, iwork.data(), &info, (size_t) 1);
    if (info != 0) throw std::runtime_error("dgesdd workspace query failed");
    lwork = (int) tmp;
    std::vector<double> work(lwork > 0 ? (size_t) lwork : 1u);
    dgesdd_(&jobz, &mm, &nn, X.memptr(), &lda, S.memptr(), U.memptr(), &lda,
            VT.memptr(), &mnn, work.data(), &lwork, iwork.data(), &info,
            (size_t) 1);
    if (info != 0) throw std::runtime_error("dgesdd failed");
    arma::mat V(n, (arma::uword) q);            /* loadings = t(vt[0:q]) */
    for (arma::uword pc = 0; pc < (arma::uword) q; ++pc)
        V.col(pc) = VT.row(pc).t();
    return arma2np(V);
}

/* ------------------------------------------------------------------ *
 * Z-score route parity with R (ZscoreMatrix.R):
 *   l2fc  = log2(counts + 1) - log2(normalizationFactors + 1)
 *   Z     = (l2fc - rowMeans(l2fc)) / rowSds(l2fc)
 *
 * R's log2() resolves to libm log2 (verified bit-equal to math.log2);
 * numpy's SIMD log2 differs by 1 ulp on a few cells, hence this kernel.
 * rowMeans: base R do_rowmeans accumulates in long double (sequential).
 * rowSds  : matrixStats rowVars_lowlevel_template.h, refine=TRUE:
 *             double sequential sum -> mu = sum/n
 *             double sequential sum of (x - mu) -> mu += sum/n
 *             double sequential sum of (x - mu)^2 -> /(n-1) -> sqrt
 * ------------------------------------------------------------------ */
static py::array_t<double> log2_mat(const darr &xa){
    arma::mat X = np2arma(xa, "x");
    arma::mat Y(X.n_rows, X.n_cols);
    const arma::uword R = X.n_rows, C = X.n_cols;
#pragma omp parallel for schedule(static)
    for (arma::uword i = 0; i < R; ++i)
        for (arma::uword j = 0; j < C; ++j)
            Y(i, j) = std::log2(X(i, j));
    return arma2np(Y);
}

static arma::vec rowmeans_ld(const arma::mat &X){
    const arma::uword R = X.n_rows, C = X.n_cols;
    arma::vec m(R, arma::fill::zeros);
    for (arma::uword i = 0; i < R; ++i) {
        long double s = 0.0L;
        for (arma::uword j = 0; j < C; ++j) s += (long double) X(i, j);
        m[i] = (double) (s / (long double) C);
    }
    return m;
}

static arma::vec row_sds(const arma::mat &X){
    const arma::uword R = X.n_rows, C = X.n_cols;
    arma::vec sd(R, arma::fill::zeros);
    for (arma::uword i = 0; i < R; ++i) {
        double sum = 0.0;
        for (arma::uword j = 0; j < C; ++j) sum += X(i, j);
        double mu = sum / (double) C;
        double corr = 0.0;
        for (arma::uword j = 0; j < C; ++j) corr += (X(i, j) - mu);
        mu += corr / (double) C;
        double s2 = 0.0;
        for (arma::uword j = 0; j < C; ++j) {
            const double d = X(i, j) - mu;
            s2 += d * d;
        }
        sd[i] = std::sqrt(s2 / (double) (C - 1));
    }
    return sd;
}

static py::array_t<double> rowmeans_ld_np(const darr &xa){
    arma::vec m = rowmeans_ld(np2arma(xa, "x"));
    py::ssize_t shp[1] = {(py::ssize_t) m.n_elem};
    py::array_t<double> out(shp);
    std::memcpy(out.mutable_data(), m.memptr(), sizeof(double) * m.n_elem);
    return out;
}

static py::array_t<double> row_sds_np(const darr &xa){
    arma::vec v = row_sds(np2arma(xa, "x"));
    py::ssize_t shp[1] = {(py::ssize_t) v.n_elem};
    py::array_t<double> out(shp);
    std::memcpy(out.mutable_data(), v.memptr(), sizeof(double) * v.n_elem);
    return out;
}

/* ------------------------------------------------------------------ *
 * R OUTRIDER pValMatrix(): two-sided negative-binomial p-values using
 * R's own mathlib (TOMS708 bratio, dnbinom_mu) vendored under src/rmath.
 *
 *   pless <- pnbinom(x, size, mu = normFact*mu)      (lower.tail = TRUE)
 *   dval  <- dnbinom(x, size, mu = normFact*mu)
 *   p     <- 2 * pmin(0.5, pless, 1 - pless + dval)
 *
 * Verified bit-identical to R 4.5.3 on all 128000 cells of the toy set.
 * ------------------------------------------------------------------ */
extern "C" {
double pnbinom_mu(double, double, double, int, int);
double dnbinom_mu(double, double, double, int);
}

static py::array_t<double> pval_matrix(const darr &ka, const darr &tha,
                                       const darr &nfa){
    arma::mat K  = np2arma(ka, "k");
    arma::mat TH = np2arma(tha, "theta");
    arma::mat NF = np2arma(nfa, "normF");
    if (K.n_rows != TH.n_rows || K.n_cols != TH.n_cols ||
        K.n_rows != NF.n_rows || K.n_cols != NF.n_cols)
        throw std::invalid_argument("pval_matrix: shape mismatch");
    arma::mat P(K.n_rows, K.n_cols);
    const arma::uword G = K.n_rows, S = K.n_cols;
#pragma omp parallel for schedule(static)
    for (arma::uword g = 0; g < G; ++g)
        for (arma::uword s = 0; s < S; ++s) {
            const double x = K(g, s), size = TH(g, s), mu = NF(g, s);
            const double pless = pnbinom_mu(x, size, mu, 1, 0);
            const double dval  = dnbinom_mu(x, size, mu, 0);
            double v = 1.0 - pless + dval;
            double w = (pless < 0.5) ? pless : 0.5;
            if (v < w) w = v;
            P(g, s) = 2.0 * w;
        }
    return arma2np(P);
}

PYBIND11_MODULE(_ol, m) {
    m.doc() = "Standalone OUTRIDER C++ kernels (E/D/theta/lossED)";
    m.def("est_theta", &est_theta, py::arg("cts"), py::arg("mu"),
          py::arg("mask"), py::arg("theta_c"), py::arg("lower"), py::arg("upper"),
          py::arg("tol") = 2.345e-4, py::arg("n_threads") = 0);
    m.def("init_sf", &init_sf, py::arg("cts"),
          "estimateSizeFactors.OUTRIDER: median-of-ratios sf (S,) — glibc log/exp");
    m.def("init_b", &init_b, py::arg("cts"),
          "b(ods) init: rowMeans(log(counts+1)) (G,) — glibc log");
    m.def("init_x", &init_x, py::arg("cts"), py::arg("sf"),
          "x(ods) accessor: S x G (bit-exact colMeans(ld) centering — glibc log");
    m.def("pca_loadings", &pca_loadings, py::arg("x"), py::arg("q"),
          "R pcaMethods::pca loadings: ld-center prep + dgesdd (La.svd), G x q");
    m.def("pval_matrix", &pval_matrix, py::arg("k"), py::arg("theta"),
          py::arg("normf"),
          "R pValMatrix two-sided nbinom p-values via vendored TOMS708 mathlib");
    m.def("log2_", [](const darr &x) { return log2_mat(x); }, py::arg("x"),
          "elementwise libm log2 (R's log2)");
    m.def("rowmeans_ld", &rowmeans_ld_np, py::arg("x"),
          "base R rowMeans: long double sequential accumulation");
    m.def("row_sd", &row_sds_np, py::arg("x"),
          "matrixStats rowSds (refine=TRUE): double sequential sums");
    m.def("h_mat", &h_mat, py::arg("x"), py::arg("E"),
          "Bitwise port of R's x(ods) %*% E(ods): samples x q");
    m.def("predict_c", &predict_c, py::arg("x"), py::arg("E"), py::arg("D"),
          py::arg("b"), py::arg("sf"),
          "Bitwise port of R OUTRIDER_fast predictMatC: "
          "exp((x*E*D.t() + b), clamped) * sf -> samples x genes");
    m.def("loss_ed", &loss_ed, py::arg("k"), py::arg("y_exp"),
          py::arg("theta_mat"), py::arg("n_threads") = 0);
    m.def("fit_d_all", &fit_d_all, py::arg("k"), py::arg("H"), py::arg("D0"),
          py::arg("b0"), py::arg("sf"), py::arg("mask"), py::arg("theta"),
          py::arg("theta_c"), py::arg("lb") = -100.0, py::arg("ub") = 100.0,
          py::arg("maxit") = 100, py::arg("lmm") = 5,
          py::arg("factr") = 1e7, py::arg("pgtol") = 0.0,
          py::arg("n_threads") = 0);
    m.def("est_e", &est_e, py::arg("E"), py::arg("D"), py::arg("k"),
          py::arg("b"), py::arg("x"), py::arg("sf"), py::arg("theta"),
          py::arg("mask"), py::arg("theta_c"),
          py::arg("lb") = -100.0, py::arg("ub") = 100.0,
          py::arg("maxit") = 100, py::arg("lmm") = 5,
          py::arg("factr") = 1e7, py::arg("pgtol") = 0.0,
          py::arg("n_threads") = 0);
}
