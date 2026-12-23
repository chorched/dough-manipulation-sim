"""Order of the dough parameters in a material row."""
NBR = 6                      # max Maxwell branches
P_K, P_G0, P_SY0, P_HY, P_KH, P_EC, P_MD, P_RHO, P_D0, P_D1 = range(10)
P_G = 10                     # G_1..G_NBR
P_TAU = P_G + NBR            # tau_1..tau_NBR
P_HA = P_TAU + NBR          # hardening-measure mix: 0 = equivalent plastic strain (von Mises), 1 = max principal plastic log strain
NPAR = P_HA + 1
