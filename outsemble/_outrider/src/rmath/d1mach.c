/*
 *  Machine constants, extracted from R's src/nmath/d1mach.c and i1mach.c
 *  (Copyright (C) 1998 Ross Ihaka, 2000-2024 The R Core Team, GPL-2+).
 *  Only the Rf_* entry points are kept; the F77 wrappers are not needed.
 */
#include "ol_nmath.h"

attribute_hidden double Rf_d1mach(int i)
{
    switch (i) {
    case 1: return DBL_MIN;
    case 2: return DBL_MAX;
    case 3: return 0.5 * DBL_EPSILON;
    case 4: return DBL_EPSILON;
    case 5: return M_LOG10_2;
    default: return 0.0;
    }
}

attribute_hidden int Rf_i1mach(int i)
{
    switch (i) {
    case  1: return 5;
    case  2: return 6;
    case  3: return 0;
    case  4: return 0;
    case  5: return CHAR_BIT * (int) sizeof(int);
    case  6: return (int) (sizeof(int) / sizeof(char));
    case  7: return 2;
    case  8: return CHAR_BIT * (int) sizeof(int) - 1;
    case  9: return INT_MAX;
    case 10: return FLT_RADIX;
    case 11: return FLT_MANT_DIG;
    case 12: return FLT_MIN_EXP;
    case 13: return FLT_MAX_EXP;
    case 14: return DBL_MANT_DIG;
    case 15: return DBL_MIN_EXP;
    case 16: return DBL_MAX_EXP;
    default: return 0;
    }
}
