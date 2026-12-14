/* logspace_add/sub from R src/nmath/pgamma.c, plus the (unreachable for
 * finite size) Poisson limit used by pnbinom_mu when size == Inf. */
#include "ol_nmath.h"
#include "ol_dpq.h"

double logspace_add(double logx, double logy)
{
    return fmax2(logx, logy) + log1p(exp(-fabs(logx - logy)));
}

double logspace_sub(double logx, double logy)
{
    return logx + R_Log1_Exp(logy - logx);
}

double ppois(double x, double lambda, int lower_tail, int log_p)
{
    (void) x; (void) lambda; (void) lower_tail; (void) log_p;
    return ML_NAN; /* only reached for size == Inf (never: theta finite) */
}
