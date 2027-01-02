"""Optional Numba @njit(parallel=True) acceleration kernels for lr_v7_fast."""

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def fill_grids_nb(plane, grid, log_lut, is_u16):
    h, w = plane.shape
    gh = (h + grid - 1) // grid
    gw = (w + grid - 1) // grid
    if gh < 1:
        gh = 1
    if gw < 1:
        gw = 1
    bg_grid = np.zeros((gh, gw), dtype=np.float32)
    sgrid = np.zeros((gh, gw), dtype=np.float32)
    half_g = grid // 2
    for cell in prange(gh * gw):
        gy_i = cell // gw
        gx_i = cell % gw
        gy0 = gy_i * grid
        gy1 = gy0 + grid
        if gy1 > h:
            gy1 = h
        gx0 = gx_i * grid
        gx1 = gx0 + grid
        if gx1 > w:
            gx1 = w
        ch = gy1 - gy0
        cw = gx1 - gx0
        if (gh >= 2 and ch < half_g) or (gw >= 2 and cw < half_g):
            continue
        sh = (ch + 1) // 2
        sw = (cw + 1) // 2
        vals = np.empty(sh * sw, dtype=np.float32)
        n_pos = 0
        has_zero = False
        for y in range(gy0, gy1, 2):
            for x in range(gx0, gx1, 2):
                v = float(plane[y, x])
                if v > 0.0:
                    vals[n_pos] = v
                    n_pos += 1
                else:
                    has_zero = True
        if not has_zero:
            # Verify no zero within 2 px of any sampled pixel before assuming clean
            for y in range(gy0, gy1, 2):
                if has_zero:
                    break
                for x in range(gx0, gx1, 2):
                    y0m = y - 2 if y - 2 >= gy0 else gy0
                    y1m = y + 2 if y + 2 < gy1 else gy1 - 1
                    x0m = x - 2 if x - 2 >= gx0 else gx0
                    x1m = x + 2 if x + 2 < gx1 else gx1 - 1
                    if plane[y0m, x] <= 0 or plane[y1m, x] <= 0 or plane[y, x0m] <= 0 or plane[y, x1m] <= 0:
                        has_zero = True
                        break
        if not has_zero and n_pos > 0:
            arr = vals[:n_pos]
            arr.sort()
            k_f = 0.10 * (n_pos - 1)
            k0 = int(k_f)
            k1 = k0 + 1 if k0 + 1 < n_pos else k0
            bg_grid[gy_i, gx_i] = arr[k0] + (k_f - k0) * (arr[k1] - arr[k0])
        elif n_pos > 0:
            n_in = 0
            for y in range(gy0, gy1, 2):
                for x in range(gx0, gx1, 2):
                    y0m = y - 2 if y - 2 >= gy0 else gy0
                    y1m = y + 2 if y + 2 < gy1 else gy1 - 1
                    x0m = x - 2 if x - 2 >= gx0 else gx0
                    x1m = x + 2 if x + 2 < gx1 else gx1 - 1
                    ok = True
                    for yy in range(y0m, y1m + 1):
                        for xx in range(x0m, x1m + 1):
                            if plane[yy, xx] <= 0:
                                ok = False
                                break
                        if not ok:
                            break
                    if ok:
                        vals[n_in] = float(plane[y, x])
                        n_in += 1
            if n_in >= 32 and n_in * 2 >= sh * sw:
                arr = vals[:n_in]
                arr.sort()
                k_f = 0.10 * (n_in - 1)
                k0 = int(k_f)
                k1 = k0 + 1 if k0 + 1 < n_in else k0
                bg_grid[gy_i, gx_i] = arr[k0] + (k_f - k0) * (arr[k1] - arr[k0])

        # Exact cv2.Laplacian(..., ksize=3) diagonal kernel [2,0,2; 0,-8,0; 2,0,2] with image-boundary reflect
        if ch >= 6 and cw >= 6:
            sum_l = 0.0
            sum_l2 = 0.0
            cnt_l = 0
            for y in range(gy0, gy1, 2):
                ym1 = y - 1 if y > 0 else 1
                yp1 = y + 1 if y + 1 < h else h - 2
                for x in range(gx0, gx1, 2):
                    xm1 = x - 1 if x > 0 else 1
                    xp1 = x + 1 if x + 1 < w else w - 2
                    if has_zero:
                        y0m = y - 2 if y - 2 >= gy0 else gy0
                        y1m = y + 2 if y + 2 < gy1 else gy1 - 1
                        x0m = x - 2 if x - 2 >= gx0 else gx0
                        x1m = x + 2 if x + 2 < gx1 else gx1 - 1
                        ok = True
                        for yy in range(y0m, y1m + 1):
                            for xx in range(x0m, x1m + 1):
                                if plane[yy, xx] <= 0:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if not ok:
                            continue
                    if is_u16:
                        lc = log_lut[int(plane[y, x])]
                        lul = log_lut[int(plane[ym1, xm1])]
                        lur = log_lut[int(plane[ym1, xp1])]
                        ldl = log_lut[int(plane[yp1, xm1])]
                        ldr = log_lut[int(plane[yp1, xp1])]
                    else:
                        vc = float(plane[y, x])
                        lc = np.log1p(vc if vc > 0.0 else 0.0)
                        vul = float(plane[ym1, xm1])
                        lul = np.log1p(vul if vul > 0.0 else 0.0)
                        vur = float(plane[ym1, xp1])
                        lur = np.log1p(vur if vur > 0.0 else 0.0)
                        vdl = float(plane[yp1, xm1])
                        ldl = np.log1p(vdl if vdl > 0.0 else 0.0)
                        vdr = float(plane[yp1, xp1])
                        ldr = np.log1p(vdr if vdr > 0.0 else 0.0)
                    lv = 2.0 * (lul + lur + ldl + ldr) - 8.0 * lc
                    sum_l += lv
                    sum_l2 += lv * lv
                    cnt_l += 1
            if cnt_l > 0 and (not has_zero or (cnt_l >= 32 and cnt_l * 2 >= sh * sw)):
                mean_l = sum_l / cnt_l
                var_l = sum_l2 / cnt_l - mean_l * mean_l
                sgrid[gy_i, gx_i] = np.float32(var_l if var_l > 0.0 else 0.0)
    return bg_grid, sgrid


@njit(parallel=True, cache=True)
def sample_bead_ops_nb(
    plane, xi, yi, bg_grid, sgrid_log, log_lut, is_u16,
    o01_y, o01_x, w01, o12_y, o12_x, w12, o23_y, o23_x, w23, o35_y, o35_x, w35,
):
    h, w = plane.shape
    gh, gw = bg_grid.shape
    n = len(xi)
    bg_v = np.empty(n, dtype=np.float32)
    sharp_raw = np.empty(n, dtype=np.float32)
    v_c = np.empty(n, dtype=np.float32)
    v_min3 = np.empty(n, dtype=np.float32)
    v_min3_x = np.empty(n, dtype=np.float32)
    v_max3 = np.empty(n, dtype=np.float32)
    l_01 = np.empty(n, dtype=np.float32)
    l_12 = np.empty(n, dtype=np.float32)
    l_23 = np.empty(n, dtype=np.float32)
    l_35 = np.empty(n, dtype=np.float32)
    gx = np.empty(n, dtype=np.float32)
    gy = np.empty(n, dtype=np.float32)

    gw_w = np.float32(gw) / np.float32(w)
    gh_h = np.float32(gh) / np.float32(h)
    gw_max = np.float32(gw) - np.float32(1.0001)
    gh_max = np.float32(gh) - np.float32(1.0001)
    n01, n12, n23, n35 = len(o01_y), len(o12_y), len(o23_y), len(o35_y)

    for i in prange(n):
        x = xi[i]
        y = yi[i]
        u = (np.float32(x) + np.float32(0.5)) * gw_w - np.float32(0.5)
        if u < 0.0:
            u = np.float32(0.0)
        elif u > gw_max:
            u = gw_max
        v = (np.float32(y) + np.float32(0.5)) * gh_h - np.float32(0.5)
        if v < 0.0:
            v = np.float32(0.0)
        elif v > gh_max:
            v = gh_max
        u0 = int(u)
        v0 = int(v)
        u1 = u0 + 1 if u0 + 1 < gw else gw - 1
        v1 = v0 + 1 if v0 + 1 < gh else gh - 1
        fu = u - np.float32(u0)
        fv = v - np.float32(v0)
        omfu = np.float32(1.0) - fu
        omfv = np.float32(1.0) - fv
        bv = omfv * (omfu * bg_grid[v0, u0] + fu * bg_grid[v0, u1]) + fv * (
            omfu * bg_grid[v1, u0] + fu * bg_grid[v1, u1]
        )
        bg_v[i] = bv if bv > 1.0 else np.float32(1.0)
        sharp_raw[i] = omfv * (omfu * sgrid_log[v0, u0] + fu * sgrid_log[v0, u1]) + fv * (
            omfu * sgrid_log[v1, u0] + fu * sgrid_log[v1, u1]
        )

        xm1 = x - 1 if x > 0 else 0
        xp1 = x + 1 if x + 1 < w else w - 1
        ym1 = y - 1 if y > 0 else 0
        yp1 = y + 1 if y + 1 < h else h - 1
        p0 = np.float32(plane[ym1, xm1])
        p1 = np.float32(plane[ym1, x])
        p2 = np.float32(plane[ym1, xp1])
        p3 = np.float32(plane[y, xm1])
        p4 = np.float32(plane[y, x])
        p5 = np.float32(plane[y, xp1])
        p6 = np.float32(plane[yp1, xm1])
        p7 = np.float32(plane[yp1, x])
        p8 = np.float32(plane[yp1, xp1])
        v_c[i] = p4
        mn_cr = p1
        if p3 < mn_cr:
            mn_cr = p3
        if p4 < mn_cr:
            mn_cr = p4
        if p5 < mn_cr:
            mn_cr = p5
        if p7 < mn_cr:
            mn_cr = p7
        v_min3_x[i] = mn_cr
        mn = mn_cr
        if p0 < mn:
            mn = p0
        if p2 < mn:
            mn = p2
        if p6 < mn:
            mn = p6
        if p8 < mn:
            mn = p8
        v_min3[i] = mn
        mx = p0
        if p1 > mx:
            mx = p1
        if p2 > mx:
            mx = p2
        if p3 > mx:
            mx = p3
        if p4 > mx:
            mx = p4
        if p5 > mx:
            mx = p5
        if p6 > mx:
            mx = p6
        if p7 > mx:
            mx = p7
        if p8 > mx:
            mx = p8
        v_max3[i] = mx

        rxm = x - 1 if x > 0 else 1
        rxp = x + 1 if x + 1 < w else w - 2
        rym = y - 1 if y > 0 else 1
        ryp = y + 1 if y + 1 < h else h - 2
        if is_u16:
            lp0 = log_lut[int(plane[rym, rxm])]
            lp1 = log_lut[int(plane[rym, x])]
            lp2 = log_lut[int(plane[rym, rxp])]
            lp3 = log_lut[int(plane[y, rxm])]
            lp5 = log_lut[int(plane[y, rxp])]
            lp6 = log_lut[int(plane[ryp, rxm])]
            lp7 = log_lut[int(plane[ryp, x])]
            lp8 = log_lut[int(plane[ryp, rxp])]
        else:
            lp0 = np.log1p(max(np.float32(plane[rym, rxm]), np.float32(0.0)))
            lp1 = np.log1p(max(np.float32(plane[rym, x]), np.float32(0.0)))
            lp2 = np.log1p(max(np.float32(plane[rym, rxp]), np.float32(0.0)))
            lp3 = np.log1p(max(np.float32(plane[y, rxm]), np.float32(0.0)))
            lp5 = np.log1p(max(np.float32(plane[y, rxp]), np.float32(0.0)))
            lp6 = np.log1p(max(np.float32(plane[ryp, rxm]), np.float32(0.0)))
            lp7 = np.log1p(max(np.float32(plane[ryp, x]), np.float32(0.0)))
            lp8 = np.log1p(max(np.float32(plane[ryp, rxp]), np.float32(0.0)))
        gx[i] = (lp2 + np.float32(2.0) * lp5 + lp8) - (lp0 + np.float32(2.0) * lp3 + lp6)
        gy[i] = (lp6 + np.float32(2.0) * lp7 + lp8) - (lp0 + np.float32(2.0) * lp1 + lp2)

        if x >= 6 and x + 6 < w and y >= 6 and y + 6 < h:
            acc = np.float32(0.0)
            for k in range(n01):
                pv = plane[y + o01_y[k], x + o01_x[k]]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_01[i] = acc * w01
            acc = np.float32(0.0)
            for k in range(n12):
                pv = plane[y + o12_y[k], x + o12_x[k]]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_12[i] = acc * w12
            acc = np.float32(0.0)
            for k in range(n23):
                pv = plane[y + o23_y[k], x + o23_x[k]]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_23[i] = acc * w23
            acc = np.float32(0.0)
            for k in range(n35):
                pv = plane[y + o35_y[k], x + o35_x[k]]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_35[i] = acc * w35
        else:
            acc = np.float32(0.0)
            for k in range(n01):
                yy = y + o01_y[k]
                xx = x + o01_x[k]
                if yy < 0:
                    yy = -yy - 1
                elif yy >= h:
                    yy = 2 * h - yy - 1
                if xx < 0:
                    xx = -xx - 1
                elif xx >= w:
                    xx = 2 * w - xx - 1
                pv = plane[yy, xx]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_01[i] = acc * w01
            acc = np.float32(0.0)
            for k in range(n12):
                yy = y + o12_y[k]
                xx = x + o12_x[k]
                if yy < 0:
                    yy = -yy - 1
                elif yy >= h:
                    yy = 2 * h - yy - 1
                if xx < 0:
                    xx = -xx - 1
                elif xx >= w:
                    xx = 2 * w - xx - 1
                pv = plane[yy, xx]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_12[i] = acc * w12
            acc = np.float32(0.0)
            for k in range(n23):
                yy = y + o23_y[k]
                xx = x + o23_x[k]
                if yy < 0:
                    yy = -yy - 1
                elif yy >= h:
                    yy = 2 * h - yy - 1
                if xx < 0:
                    xx = -xx - 1
                elif xx >= w:
                    xx = 2 * w - xx - 1
                pv = plane[yy, xx]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_23[i] = acc * w23
            acc = np.float32(0.0)
            for k in range(n35):
                yy = y + o35_y[k]
                xx = x + o35_x[k]
                if yy < 0:
                    yy = -yy - 1
                elif yy >= h:
                    yy = 2 * h - yy - 1
                if xx < 0:
                    xx = -xx - 1
                elif xx >= w:
                    xx = 2 * w - xx - 1
                pv = plane[yy, xx]
                acc += log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
            l_35[i] = acc * w35
    return bg_v, sharp_raw, v_c, v_min3, v_min3_x, v_max3, l_01, l_12, l_23, l_35, gx, gy


@njit(parallel=True, cache=True)
def geom_lean_nb(xy, ni16, nd16):
    n = len(xy)
    ux = np.empty(n, dtype=np.float32)
    uy = np.empty(n, dtype=np.float32)
    d1 = np.empty(n, dtype=np.float32)
    for i in prange(n):
        d1[i] = np.float32(nd16[i, 0] * 0.1)
        idx = ni16[i, 0]
        dx = np.float32(xy[idx, 0] - xy[i, 0])
        dy = np.float32(xy[idx, 1] - xy[i, 1])
        nrm = np.sqrt(dx * dx + dy * dy)
        if nrm < 1e-4:
            nrm = np.float32(1e-4)
        invn = np.float32(1.0) / nrm
        ux[i] = dx * invn
        uy[i] = dy * invn
    return ux, uy, d1


@njit(parallel=True, cache=True)
def nbr_sum_gauss_nb(pos_d, ni, nd, k_use, inv_2sig2):
    n = len(pos_d)
    out = np.empty(n, dtype=np.float32)
    c_inv = np.float32(inv_2sig2)
    for i in prange(n):
        s = np.float32(0.0)
        for j in range(k_use):
            dj = nd[i, j]
            s += pos_d[ni[i, j]] * np.exp(c_inv * dj * dj)
        out[i] = s
    return out


@njit(parallel=True, cache=True)
def nbr_sum_exp_nb(pos_d, ni, nd, k_use):
    n = len(pos_d)
    out = np.empty(n, dtype=np.float32)
    inv22 = np.float32(-1.0 / 2.2)
    for i in prange(n):
        s = np.float32(0.0)
        for j in range(k_use):
            s += pos_d[ni[i, j]] * np.exp(inv22 * nd[i, j])
        out[i] = s
    return out


@njit(parallel=True, cache=True)
def fused_nbr_sums_sat_lean_nb(sat_self, sat_frac, exc_c, ni, nd, k12, k6):
    n = len(exc_c)
    sat_nbr = np.empty(n, dtype=np.float32)
    sat_nbr_exc = np.empty(n, dtype=np.float32)
    nbr_sum_c = np.empty(n, dtype=np.float32)
    sat_any = np.empty(n, dtype=np.float32)
    inv22 = np.float32(-1.0 / 2.2)
    for i in prange(n):
        sn = np.float32(0.0)
        se = np.float32(0.0)
        nc = np.float32(0.0)
        sa = np.float32(0.0)
        for j in range(k12):
            idx = ni[i, j]
            wt = np.exp(inv22 * nd[i, j])
            ss = sat_self[idx]
            sn += ss * wt
            se += sat_frac[idx] * wt
            nc += exc_c[idx] * wt
            if j < k6 and ss > sa:
                sa = ss
        sat_nbr[i] = sn
        sat_nbr_exc[i] = se
        nbr_sum_c[i] = nc
        sat_any[i] = sa
    return sat_nbr, sat_nbr_exc, nbr_sum_c, sat_any


@njit(parallel=True, cache=True)
def geom_nb(xy, ni6, nd6, nbr_d):
    n = len(xy)
    k6 = ni6.shape[1]
    k12 = nbr_d.shape[1]
    ux = np.empty(n, dtype=np.float32)
    uy = np.empty(n, dtype=np.float32)
    d1 = np.empty(n, dtype=np.float32)
    ux6 = np.empty((n, k6), dtype=np.float32)
    uy6 = np.empty((n, k6), dtype=np.float32)
    ww30 = np.empty((n, k6), dtype=np.float32)
    ww45 = np.empty((n, k6), dtype=np.float32)
    ww_exp = np.empty((n, k12), dtype=np.float32)
    inv30 = np.float32(-0.5 / 9.0)
    inv45 = np.float32(-0.5 / 20.25)
    inv22 = np.float32(-1.0 / 2.2)
    for i in prange(n):
        x0 = xy[i, 0]
        y0 = xy[i, 1]
        d1[i] = np.float32(nd6[i, 0] * 0.1)
        for j in range(k6):
            idx = ni6[i, j]
            dx = np.float32(xy[idx, 0] - x0)
            dy = np.float32(xy[idx, 1] - y0)
            nrm = np.sqrt(dx * dx + dy * dy)
            if nrm < 1e-4:
                nrm = np.float32(1e-4)
            invn = np.float32(1.0) / nrm
            ux6[i, j] = dx * invn
            uy6[i, j] = dy * invn
            if j == 0:
                ux[i] = dx * invn
                uy[i] = dy * invn
            dj = nd6[i, j]
            ww30[i, j] = np.exp(inv30 * dj * dj)
            ww45[i, j] = np.exp(inv45 * dj * dj)
        for j in range(k12):
            ww_exp[i, j] = np.exp(inv22 * nbr_d[i, j])
    return ux, uy, d1, ux6, uy6, ww30, ww45, ww_exp


@njit(parallel=True, cache=True)
def nbr_sum_nb(pos_d, nbr_idx, ww):
    n = len(pos_d)
    k = nbr_idx.shape[1]
    out = np.empty(n, dtype=np.float32)
    for i in prange(n):
        s = np.float32(0.0)
        for j in range(k):
            s += pos_d[nbr_idx[i, j]] * ww[i, j]
        out[i] = s
    return out


@njit(parallel=True, cache=True)
def fused_nbr_sums_sat_nb(sat_self, sat_frac, exc_c, nbr_idx, ww_exp, k6):
    n = len(exc_c)
    k = nbr_idx.shape[1]
    sat_nbr = np.empty(n, dtype=np.float32)
    sat_nbr_exc = np.empty(n, dtype=np.float32)
    nbr_sum_c = np.empty(n, dtype=np.float32)
    sat_any = np.empty(n, dtype=np.float32)
    for i in prange(n):
        sn = np.float32(0.0)
        se = np.float32(0.0)
        nc = np.float32(0.0)
        sa = np.float32(0.0)
        for j in range(k):
            idx = nbr_idx[i, j]
            wt = ww_exp[i, j]
            ss = sat_self[idx]
            sn += ss * wt
            se += sat_frac[idx] * wt
            nc += exc_c[idx] * wt
            if j < k6 and ss > sa:
                sa = ss
        sat_nbr[i] = sn
        sat_nbr_exc[i] = se
        nbr_sum_c[i] = nc
        sat_any[i] = sa
    return sat_nbr, sat_nbr_exc, nbr_sum_c, sat_any


@njit(parallel=True, cache=True)
def fit_beta_grid_nb(raw_sig, nbr_sum, order, offsets, has_off, off_mask, beta_g, grid_n, shrink, max_beta):
    nc = len(offsets) - 1
    beta_grid = np.full(nc, beta_g, dtype=np.float32)
    for cid in prange(nc):
        s0 = offsets[cid]
        s1 = offsets[cid + 1]
        cnt = s1 - s0
        if cnt < 100:
            continue
        if has_off:
            n_mk = 0
            sx = 0.0
            sy = 0.0
            for k in range(s0, s1):
                idx = order[k]
                if off_mask[idx]:
                    sx += nbr_sum[idx]
                    sy += raw_sig[idx]
                    n_mk += 1
            if n_mk < 50:
                continue
            xm = sx / n_mk
            ym = sy / n_mk
            num = 0.0
            den = 0.0
            for k in range(s0, s1):
                idx = order[k]
                if off_mask[idx]:
                    xc = nbr_sum[idx] - xm
                    num += xc * (raw_sig[idx] - ym)
                    den += xc * xc
        else:
            step = cnt // 2000
            if step < 1:
                step = 1
            ns = (cnt + step - 1) // step
            sv = np.empty(ns, dtype=np.float32)
            j = 0
            for k in range(s0, s1, step):
                sv[j] = raw_sig[order[k]]
                j += 1
            sv[:j].sort()
            kf = 0.65 * (j - 1)
            k0 = int(kf)
            k1 = k0 + 1 if k0 + 1 < j else k0
            thr = sv[k0] + (kf - k0) * (sv[k1] - sv[k0])
            n_mk = 0
            sx = 0.0
            sy = 0.0
            for k in range(s0, s1):
                idx = order[k]
                yv = raw_sig[idx]
                if yv <= thr:
                    sx += nbr_sum[idx]
                    sy += yv
                    n_mk += 1
            if n_mk < 50:
                continue
            xm = sx / n_mk
            ym = sy / n_mk
            num = 0.0
            den = 0.0
            for k in range(s0, s1):
                idx = order[k]
                yv = raw_sig[idx]
                if yv <= thr:
                    xc = nbr_sum[idx] - xm
                    num += xc * (yv - ym)
                    den += xc * xc
        if den < 1e-6:
            continue
        b_loc = num / (den + 1e-6)
        if b_loc < 0.0:
            b_loc = 0.0
        elif b_loc > max_beta:
            b_loc = max_beta
        lam = n_mk / (n_mk + shrink)
        beta_grid[cid] = np.float32(lam * b_loc + (1.0 - lam) * beta_g)
    return beta_grid


@njit(parallel=True, cache=True)
def apply_debleed_grid_nb(raw_sig, nbr_sum, beta_grid, grid_n, b_idx, fu, fv):
    n = len(raw_sig)
    deb = np.empty(n, dtype=np.float32)
    bleed = np.empty(n, dtype=np.float32)
    beta_xy = np.empty(n, dtype=np.float32)
    for i in prange(n):
        bi = b_idx[i]
        fui = fu[i]
        fvi = fv[i]
        b00 = beta_grid[bi]
        b10 = beta_grid[bi + 1]
        b01 = beta_grid[bi + grid_n]
        b11 = beta_grid[bi + grid_n + 1]
        bx = (np.float32(1.0) - fvi) * ((np.float32(1.0) - fui) * b00 + fui * b10) + fvi * (
            (np.float32(1.0) - fui) * b01 + fui * b11
        )
        bl = bx * nbr_sum[i]
        beta_xy[i] = bx
        bleed[i] = bl
        deb[i] = raw_sig[i] - bl
    return deb, bleed, beta_xy


@njit(parallel=True, cache=True)
def gmm_eval_nb(x, m0, m1, inv0, inv1, c_diff):
    n = len(x)
    out = np.empty(n, dtype=np.float32)
    for i in prange(n):
        d0 = x[i] - m0
        d1 = x[i] - m1
        v = c_diff + inv1 * d1 * d1 - inv0 * d0 * d0
        if v < -25.0:
            v = np.float32(-25.0)
        elif v > 25.0:
            v = np.float32(25.0)
        out[i] = v
    return out


@njit(parallel=True, cache=True)
def gmm_eval_full_nb(x, m0, m1, inv0, inv1, c_diff, inv_sd0):
    n = len(x)
    llr = np.empty(n, dtype=np.float32)
    zoff = np.empty(n, dtype=np.float32)
    for i in prange(n):
        d0 = x[i] - m0
        d1 = x[i] - m1
        v = c_diff + inv1 * d1 * d1 - inv0 * d0 * d0
        if v < -25.0:
            v = np.float32(-25.0)
        elif v > 25.0:
            v = np.float32(25.0)
        llr[i] = v
        z = d0 * inv_sd0
        if z < -8.0:
            z = np.float32(-8.0)
        elif z > 20.0:
            z = np.float32(20.0)
        zoff[i] = z
    return llr, zoff


@njit(parallel=True, cache=True)
def grad_br_away_lean_nb(plane, xy, xi, yi, p_on1, exc_c, ni, nd, k6, gx, gy, bg_v, l_bg, log_lut, is_u16):
    n = len(xi)
    h, w = plane.shape
    grad_br = np.empty(n, dtype=np.float32)
    l_away = np.empty(n, dtype=np.float32)
    inv30 = np.float32(-0.5 / 9.0)
    for i in prange(n):
        best_j = 0
        best_s = np.float32(-1.0)
        for j in range(k6):
            idx = ni[i, j]
            dj = nd[i, j]
            s = p_on1[idx] * exc_c[idx] * np.exp(inv30 * dj * dj)
            if s > best_s:
                best_s = s
                best_j = j
        if best_s > np.float32(0.1) * bg_v[i]:
            bidx = ni[i, best_j]
            dx = xy[bidx, 0] - xy[i, 0]
            dy = xy[bidx, 1] - xy[i, 1]
            nrm = np.sqrt(dx * dx + dy * dy)
            if nrm < 1e-4:
                nrm = np.float32(1e-4)
            invn = np.float32(1.0) / nrm
            uxb = dx * invn
            uyb = dy * invn
            grad_br[i] = gx[i] * uxb + gy[i] * uyb
            ax = xi[i] - int(np.rint(uxb))
            ay = yi[i] - int(np.rint(uyb))
        else:
            grad_br[i] = np.float32(0.0)
            ax = xi[i]
            ay = yi[i]
        if ax < 0:
            ax = 0
        elif ax >= w:
            ax = w - 1
        if ay < 0:
            ay = 0
        elif ay >= h:
            ay = h - 1
        pv = plane[ay, ax]
        lv = log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
        l_away[i] = lv - l_bg[i]
    return grad_br, l_away


@njit(parallel=True, cache=True)
def grad_br_away_nb(plane, xi, yi, p_on1, exc_c, ni6, ww30_6, ux6, uy6, gx, gy, bg_v, l_bg, log_lut, is_u16):
    n = len(xi)
    k6 = ni6.shape[1]
    h, w = plane.shape
    grad_br = np.empty(n, dtype=np.float32)
    l_away = np.empty(n, dtype=np.float32)
    for i in prange(n):
        best_j = 0
        best_s = np.float32(-1.0)
        for j in range(k6):
            idx = ni6[i, j]
            s = p_on1[idx] * exc_c[idx] * ww30_6[i, j]
            if s > best_s:
                best_s = s
                best_j = j
        uxb = ux6[i, best_j]
        uyb = uy6[i, best_j]
        if best_s > np.float32(0.1) * bg_v[i]:
            grad_br[i] = gx[i] * uxb + gy[i] * uyb
            ax = xi[i] - int(np.rint(uxb))
            ay = yi[i] - int(np.rint(uyb))
        else:
            grad_br[i] = np.float32(0.0)
            ax = xi[i]
            ay = yi[i]
        if ax < 0:
            ax = 0
        elif ax >= w:
            ax = w - 1
        if ay < 0:
            ay = 0
        elif ay >= h:
            ay = h - 1
        pv = plane[ay, ax]
        lv = log_lut[int(pv)] if is_u16 else np.log1p(max(np.float32(pv), np.float32(0.0)))
        l_away[i] = lv - l_bg[i]
    return grad_br, l_away


@njit(parallel=True, cache=True)
def fused_score_v7_fast_nb(
    col_score, key_feats, ch_idx, w_base, key_idx, b_val,
    llr_c, llr_m, llr_01, llr_dm, llr_dc, llr_dmw, llr_12_35,
    llr_dm_2p, llr_dc_2p, z_dm_2p,
    surv_m, surv_c, bleed_frac_m, bleed_frac_c, llr_snr_c, llr_snr_m,
    grad_nn, grad_br, d1, beta_xy, sharp,
    slope_lin, slope_log, bowl_23, bowl_35, bowl_rel,
    llr_away,
    sat_self, sat_nbr, sat_nbr_exc, sat_any_nbr, log_nbr_bg, sat_frac,
    qn_c_bg, qn_m_bg, qn_mx_bg, qn_01_bg, qn_12_bg, qn_max_bg,
    qn_deb_c, qn_deb_m, qn_c_35, qn_m_35, qn_01_35, qn_max_min, qn_12_01,
    qn_sdm_2p, qn_sdc_2p, qn_away,
):
    n = len(col_score)
    for i in prange(n):
        f = np.empty(133, dtype=np.float32)
        ldm = llr_dm[i]
        lc = llr_c[i]
        ldc = llr_dc[i]
        ldmw = llr_dmw[i]
        lm = llr_m[i]
        l12 = llr_12_35[i]
        lsnr = llr_snr_m[i]
        law = llr_away[i]
        f[0] = lc
        f[1] = lm
        f[2] = llr_01[i]
        f[3] = ldm
        f[4] = ldc
        f[5] = ldmw
        f[6] = l12
        qcb = qn_c_bg[i]
        f[7] = qcb
        f[8] = qn_m_bg[i]
        f[9] = qn_mx_bg[i]
        f[10] = qn_01_bg[i]
        f[11] = qn_12_bg[i]
        f[12] = qn_max_bg[i]
        f[13] = qn_deb_c[i]
        f[14] = qn_deb_m[i]
        f[15] = qn_c_35[i]
        f[16] = qn_m_35[i]
        f[17] = qn_01_35[i]
        f[18] = qn_max_min[i]
        f[19] = qn_12_01[i]
        f[20] = grad_nn[i]
        d1i = d1[i]
        f[21] = d1i
        sl = slope_lin[i]
        f[22] = sl
        f[23] = slope_log[i]
        b23 = bowl_23[i]
        b35 = bowl_35[i]
        f[24] = b23
        f[25] = b35
        f[26] = bowl_rel[i]
        bx = beta_xy[i]
        sh = sharp[i]
        f[27] = bx
        f[28] = sh
        sm = surv_m[i]
        sc = surv_c[i]
        bfm = bleed_frac_m[i]
        sn = sat_nbr[i]
        lnb = log_nbr_bg[i]
        pos_dm = ldm if ldm > 0.0 else np.float32(0.0)
        pos_qcb = qcb if qcb > 0.0 else np.float32(0.0)
        pos_dmw = ldmw if ldmw > 0.0 else np.float32(0.0)
        pos_lc = lc if lc > 0.0 else np.float32(0.0)
        pos_lm = lm if lm > 0.0 else np.float32(0.0)
        pos_l12 = l12 if l12 > 0.0 else np.float32(0.0)

        v = sl * pos_dm
        f[29] = v if v < 60.0 else np.float32(60.0)
        v = b35 * pos_qcb
        f[30] = np.float32(-10.0) if v < -10.0 else (np.float32(10.0) if v > 10.0 else v)
        f[31] = bx * ldm
        f[32] = bx * lc
        f[33] = d1i * ldm
        f[34] = d1i * ldc
        f[35] = sl * (np.float32(1.0) - sm)
        f[36] = llr_dm_2p[i]
        f[37] = llr_dc_2p[i]
        f[38] = qn_sdm_2p[i]
        f[39] = qn_sdc_2p[i]
        f[40] = sm
        f[41] = sc
        f[42] = bfm
        f[43] = bleed_frac_c[i]
        f[44] = llr_snr_c[i]
        f[45] = lsnr
        f[46] = z_dm_2p[i]
        f[47] = grad_br[i]
        f[48] = law
        f[49] = qn_away[i]
        f[50] = sat_self[i]
        f[51] = sn
        f[52] = sat_nbr_exc[i]
        f[53] = sat_any_nbr[i]
        f[54] = lnb
        f[55] = sat_frac[i]
        f[56] = sat_self[i] * ldmw
        v = sn * ldmw
        f[57] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        v = sn * lc
        f[58] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        v = sn * bfm
        f[59] = np.float32(0.0) if v < 0.0 else (np.float32(20.0) if v > 20.0 else v)
        v = bfm * pos_dmw
        f[60] = v if v < 60.0 else np.float32(60.0)
        v = bfm * pos_lm
        f[61] = v if v < 60.0 else np.float32(60.0)
        v = bfm * pos_lc
        f[62] = v if v < 60.0 else np.float32(60.0)
        v = sl * pos_dmw
        f[63] = v if v < 60.0 else np.float32(60.0)
        v = sl * pos_l12
        f[64] = v if v < 60.0 else np.float32(60.0)
        v = b23 * pos_qcb
        f[65] = np.float32(-10.0) if v < -10.0 else (np.float32(10.0) if v > 10.0 else v)
        v = b35 * pos_dmw
        f[66] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        f[67] = bx * ldmw
        f[68] = bx * lsnr
        f[69] = sh * ldmw
        f[70] = sh * b23
        f[71] = sh * b35
        f[72] = sh * sl
        f[73] = sh * l12
        v = lnb * ldmw
        f[74] = np.float32(-60.0) if v < -60.0 else (np.float32(60.0) if v > 60.0 else v)
        v = lnb * lm
        f[75] = np.float32(-60.0) if v < -60.0 else (np.float32(60.0) if v > 60.0 else v)
        v = lnb * law
        f[76] = np.float32(-60.0) if v < -60.0 else (np.float32(60.0) if v > 60.0 else v)
        f[77] = d1i * ldmw
        f[78] = d1i * sl
        v = (np.float32(1.0) - sc) * pos_lc
        f[79] = np.float32(-20.0) if v < -20.0 else (np.float32(60.0) if v > 60.0 else v)
        v = (ldmw - law) * pos_dmw * np.float32(0.1)
        f[80] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        for j in range(81, 92):
            f[j] = np.float32(0.0)
        f[92] = sl - np.float32(0.5) if sl > 0.5 else np.float32(0.0)
        f[93] = sl - np.float32(1.0) if sl > 1.0 else np.float32(0.0)
        f[94] = bfm - np.float32(0.5) if bfm > 0.5 else np.float32(0.0)
        f[95] = bfm - np.float32(1.0) if bfm > 1.0 else np.float32(0.0)
        f[96] = b35 if b35 > 0.0 else np.float32(0.0)
        f[97] = pos_dmw
        f[98] = ldmw - np.float32(3.0) if ldmw > 3.0 else np.float32(0.0)
        f[99] = np.float32(0.5) - sm if sm < 0.5 else np.float32(0.0)
        f[100] = lnb - np.float32(1.0) if lnb > 1.0 else np.float32(0.0)
        v = sl * sl
        f[101] = v if v < 16.0 else np.float32(16.0)
        v = bfm * bfm
        f[102] = v if v < 16.0 else np.float32(16.0)
        v = b35 * b35
        f[103] = v if v < 4.0 else np.float32(4.0)
        v = bx * bx
        f[104] = v if v < 1.0 else np.float32(1.0)
        tdmw = np.tanh(ldmw * np.float32(0.25))
        f[105] = tdmw
        f[106] = np.tanh(ldc * np.float32(0.25))
        f[107] = np.tanh(lm * np.float32(0.25))
        tc = np.tanh(lc * np.float32(0.25))
        f[108] = tc
        tls = np.tanh(lsnr * np.float32(0.25))
        f[109] = tls
        tla = np.tanh(law * np.float32(0.25))
        f[110] = tla
        tl12 = np.tanh(l12 * np.float32(0.25))
        f[111] = tl12
        f[112] = np.tanh(ldmw * np.float32(0.4))
        f[113] = np.tanh(ldmw / np.float32(6.0))
        f[114] = np.tanh(lm * np.float32(0.4))
        f[115] = np.tanh(lc * np.float32(0.4))
        f[116] = np.tanh(lsnr * np.float32(0.4))
        f[117] = np.tanh(law * np.float32(0.4))
        f[118] = np.tanh(l12 * np.float32(0.4))
        f[119] = np.tanh(ldc * np.float32(0.4))
        f[120] = tdmw * sl
        f[121] = tdmw * bfm
        f[122] = tdmw * bx
        f[123] = tdmw * sh
        f[124] = tdmw * sn
        f[125] = tdmw * lnb
        f[126] = tdmw * b35
        f[127] = tdmw * d1i
        f[128] = tdmw * sm
        f[129] = tc * sc
        f[130] = tla * bfm
        f[131] = tls * sl
        f[132] = tl12 * b35

        acc = np.float32(b_val)
        for j in range(133):
            acc += w_base[j] * f[j]
        col_score[i] = acc
        for k in range(52):
            key_feats[k, ch_idx, i] = f[key_idx[k]]


@njit(parallel=True, cache=True)
def rel_marg_temp_c4_nb(logits, key_feats, w_rel, w_marg, dmw_cn, q12_cn, temp_ctx, w_temp):
    n_key = key_feats.shape[0]
    n = key_feats.shape[2]
    inv4 = np.float32(0.25)
    for i in prange(n):
        r0 = np.float32(0.0)
        r1 = np.float32(0.0)
        r2 = np.float32(0.0)
        r3 = np.float32(0.0)
        m0 = np.float32(0.0)
        m1 = np.float32(0.0)
        m2 = np.float32(0.0)
        m3 = np.float32(0.0)
        for f in range(n_key):
            a0 = key_feats[f, 0, i]
            a1 = key_feats[f, 1, i]
            a2 = key_feats[f, 2, i]
            a3 = key_feats[f, 3, i]
            wr = w_rel[f]
            if wr != 0.0:
                r0 += wr * a0
                r1 += wr * a1
                r2 += wr * a2
                r3 += wr * a3
            wm = w_marg[f]
            if wm != 0.0:
                lo01 = a0 if a0 < a1 else a1
                hi01 = a1 if a0 < a1 else a0
                lo23 = a2 if a2 < a3 else a3
                hi23 = a3 if a2 < a3 else a2
                top1 = hi01 if hi01 > hi23 else hi23
                mn_hi = hi23 if hi01 > hi23 else hi01
                mx_lo = lo01 if lo01 > lo23 else lo23
                top2 = mn_hi if mn_hi > mx_lo else mx_lo
                m0 += wm * (a0 - (top2 if a0 == top1 else top1))
                m1 += wm * (a1 - (top2 if a1 == top1 else top1))
                m2 += wm * (a2 - (top2 if a2 == top1 else top1))
                m3 += wm * (a3 - (top2 if a3 == top1 else top1))
        rm = (r0 + r1 + r2 + r3) * inv4
        t0 = (r0 - rm) + m0
        t1 = (r1 - rm) + m1
        t2 = (r2 - rm) + m2
        t3 = (r3 - rm) + m3

        # 11 cross-channel margin temperature gates (indices 81..91)
        d0 = dmw_cn[0, i]; d1_v = dmw_cn[1, i]; d2 = dmw_cn[2, i]; d3 = dmw_cn[3, i]
        lo01 = d0 if d0 < d1_v else d1_v; hi01 = d1_v if d0 < d1_v else d0
        lo23 = d2 if d2 < d3 else d3; hi23 = d3 if d2 < d3 else d2
        tp1 = hi01 if hi01 > hi23 else hi23
        tp2 = (hi23 if hi01 > hi23 else hi01)
        mx_l = lo01 if lo01 > lo23 else lo23
        tp2 = tp2 if tp2 > mx_l else mx_l
        md0 = d0 - (tp2 if d0 == tp1 else tp1)
        md1 = d1_v - (tp2 if d1_v == tp1 else tp1)
        md2 = d2 - (tp2 if d2 == tp1 else tp1)
        md3 = d3 - (tp2 if d3 == tp1 else tp1)

        q0 = q12_cn[0, i]; q1 = q12_cn[1, i]; q2 = q12_cn[2, i]; q3 = q12_cn[3, i]
        lo01 = q0 if q0 < q1 else q1; hi01 = q1 if q0 < q1 else q0
        lo23 = q2 if q2 < q3 else q3; hi23 = q3 if q2 < q3 else q2
        tp1 = hi01 if hi01 > hi23 else hi23
        tp2 = (hi23 if hi01 > hi23 else hi01)
        mx_l = lo01 if lo01 > lo23 else lo23
        tp2 = tp2 if tp2 > mx_l else mx_l
        mq0 = q0 - (tp2 if q0 == tp1 else tp1)
        mq1 = q1 - (tp2 if q1 == tp1 else tp1)
        mq2 = q2 - (tp2 if q2 == tp1 else tp1)
        mq3 = q3 - (tp2 if q3 == tp1 else tp1)

        slots = (0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5)
        clips = (80.0, 80.0, 40.0, 60.0, 60.0, 80.0, 60.0, 40.0, 15.0, 15.0, 15.0)
        for j in range(11):
            wj = w_temp[j]
            if wj == 0.0:
                continue
            sl = slots[j]
            cl = np.float32(clips[j])
            mcl = -cl
            if j < 8:
                v0 = md0 * temp_ctx[sl, 0, i]
                v1 = md1 * temp_ctx[sl, 1, i]
                v2 = md2 * temp_ctx[sl, 2, i]
                v3 = md3 * temp_ctx[sl, 3, i]
            else:
                v0 = mq0 * temp_ctx[sl, 0, i]
                v1 = mq1 * temp_ctx[sl, 1, i]
                v2 = mq2 * temp_ctx[sl, 2, i]
                v3 = mq3 * temp_ctx[sl, 3, i]
            if v0 < mcl: v0 = mcl
            elif v0 > cl: v0 = cl
            if v1 < mcl: v1 = mcl
            elif v1 > cl: v1 = cl
            if v2 < mcl: v2 = mcl
            elif v2 > cl: v2 = cl
            if v3 < mcl: v3 = mcl
            elif v3 > cl: v3 = cl
            t0 += wj * v0
            t1 += wj * v1
            t2 += wj * v2
            t3 += wj * v3

        logits[i, 0] += t0
        logits[i, 1] += t1
        logits[i, 2] += t2
        logits[i, 3] += t3
