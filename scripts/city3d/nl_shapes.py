"""Step 1 of the Netherlands: one 3DBAG file -> building shapes sorted by map tile.
3DBAG LoD 2.2 (CC BY 4.0, credit "(c) 3DBAG by tudelft3d and 3DGI"). Walls that lie in one plane are joined, and walls that
stand against a neighbour are left out, because nobody can see them."""
import gzip, hashlib, math
import numpy as np, orjson, pyproj, shapely

RR = 20037508.342789244; ZN = 2 ** 15; TW = 2 * RR / ZN
PER = 32                       # stored steps per metre
PLANE_M, PLANE_DEG = .12, 3.   # walls this close to one plane are one wall
PARTY_M, PARTY_SHARE = .35, .8 # a wall with this share of it against a neighbour is hidden
SPECK = .2                    # square metres: smaller faces are dropped
_T = pyproj.Transformer.from_crs(28992, 3857, always_xy=True)


def tile_scale(ty):
    """mercator metres per real metre in the middle of a z15 row"""
    return math.cosh((RR - (ty + .5) * TW) / 6378137)


def read(raw):
    j = orjson.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    V = np.asarray(j["vertices"], float).reshape(-1, 3)
    if "transform" in j: V = V * j["transform"]["scale"] + j["transform"]["translate"]
    return j["CityObjects"], V


def newell(P, start, n):
    """area vectors of rings: P corners, start/length per ring"""
    i = np.arange(len(P)); nxt = i + 1; last = start + n - 1; nxt[last] = start
    o = np.repeat(P[start], n, 0); return np.add.reduceat(np.cross(P - o, P[nxt] - o), start, axis=0) / 2


def shapes(raw):
    """-> {(tx, ty): arrays} and a small tally"""
    O, V = read(raw); tally = dict(buildings=0, no_model=0, faces_in=0, faces_out=0)
    corner, ringlen, nring, kind, fb, info = [], [], [], [], [], []
    KIND = dict(RoofSurface=128, WallSurface=0, OuterCeilingSurface=64)
    for key, o in O.items():
        if o["type"] != "Building": continue
        a = o["attributes"]; b = len(info); nf0 = len(kind)
        for kid in o.get("children", ()):
            for g in O[kid].get("geometry", ()):
                if g["lod"] != "2.2": continue
                ks = [KIND.get(s["type"], -1) for s in g["semantics"]["surfaces"]]
                for shell, val in zip(g["boundaries"], g["semantics"]["values"]):
                    tally["faces_in"] += len(shell)
                    for face, s in zip(shell, val):
                        k = ks[s] if s is not None else 0
                        if k < 0: continue
                        kind.append(k); fb.append(b); nring.append(len(face))
                        for ring in face: ringlen.append(len(ring)); corner.extend(ring)
        if len(kind) == nf0: tally["no_model"] += 1; continue
        fp = next((g for g in o.get("geometry", ()) if g["lod"] == "0"), None)
        info.append((int(a.get("oorspronkelijkbouwjaar") or 0), float(a["b3_z_maaiveld"]) if a.get("b3_z_maaiveld") is not None else float(V[corner[-1], 2]), int(a.get("b3_pw_datum") or 0),
                     bool(a.get("b3_kas_warenhuis") or a.get("b3_is_glas_dak")), int(hashlib.md5(key.encode()).hexdigest()[:8], 16),
                     [r[0] for r in fp["boundaries"]] if fp else []))
    tally["buildings"] = len(info)
    if not info: return {}, tally
    corner = np.asarray(corner); ringlen = np.asarray(ringlen); nring = np.asarray(nring); kind = np.asarray(kind); fb = np.asarray(fb); NB = len(info)
    mx, my = _T.transform(V[:, 0], V[:, 1]); M = np.column_stack([mx, my, V[:, 2]])
    # the tile a building belongs to, from the middle of its box
    rs = np.r_[0, np.cumsum(ringlen)[:-1]]; fr = np.r_[0, np.cumsum(nring)[:-1]]; rf = np.repeat(np.arange(len(nring)), nring); cr = np.repeat(np.arange(len(ringlen)), ringlen); cb = fb[rf[cr]]
    Q = M[corner]; bs = np.searchsorted(cb, np.arange(NB)); lo = np.minimum.reduceat(Q, bs); hi = np.maximum.reduceat(Q, bs); mid = (lo + hi) / 2
    tx = np.floor((mid[:, 0] + RR) / TW).astype(int); ty = np.floor((RR - mid[:, 1]) / TW).astype(int)
    K = np.array([tile_scale(t) for t in ty]); ox = -RR + (tx + .5) * TW; oy = RR - (ty + .5) * TW
    # metres from one common point, the same for all, so neighbours can be compared; moved to each tile's middle at the end
    k0 = K.mean(); c0 = mid[:, :2].mean(0); Q = np.column_stack([(Q[:, 0] - c0[0]) / k0, (Q[:, 1] - c0[1]) / k0, Q[:, 2]])
    N = newell(Q, rs, ringlen); A = N[fr]                       # by the outer ring
    area = np.linalg.norm(np.add.reduceat(N, fr), axis=1); d2 = np.hypot(A[:, 0], A[:, 1])
    out = []                                                    # (faces: building, kind, ring count), (rings), (corners xyz)
    keep = (kind != 0) & (area >= SPECK / 3)
    kr = keep[rf]; kc = kr[cr]; out.append((fb[keep], kind[keep], nring[keep], ringlen[kr], Q[kc]))

    w = np.nonzero((kind == 0) & (d2 > 1e-4))[0]
    if len(w):
        n = A[w, :2] / d2[w, None]; ang = np.degrees(np.arctan2(n[:, 1], n[:, 0])); p0 = Q[rs[fr[w]]]
        own = mid[fb[w], :2]; own = (own - c0) / k0             # plane offset from the building's own middle keeps rounding errors small
        off = ((p0[:, :2] - own) * n).sum(1); key = np.column_stack([fb[w], np.round(ang / PLANE_DEG) % round(360 / PLANE_DEG), np.round(off / PLANE_M)]).astype(np.int64)
        _, grp = np.unique(key, axis=0, return_inverse=True); grp = grp.ravel(); G = grp.max() + 1
        wa = d2[w]; gn = np.column_stack([np.bincount(grp, n[:, i] * wa, G) for i in (0, 1)]); gn /= np.linalg.norm(gn, axis=1)[:, None]
        gb = np.zeros(G, int); gb[grp] = fb[w]
        # wall polygons in their plane: s to the right seen from outside, z up
        isw = np.zeros(len(kind), bool); isw[w] = True; pos = np.full(len(kind), -1); pos[w] = np.arange(len(w)); wr = isw[rf]; wc = wr[cr]; q = Q[wc]; qg = grp[pos[rf[cr[wc]]]]
        gt = np.column_stack([-gn[:, 1], gn[:, 0]]); s = (q[:, :2] * gt[qg]).sum(1); gd = np.bincount(qg, (q[:, :2] * gn[qg]).sum(1), G) / np.bincount(qg, minlength=G)
        ringid = np.cumsum(wr)[cr[wc]] - 1; L = shapely.linearrings(np.column_stack([s, q[:, 2]]), indices=ringid)
        ok = np.nonzero(wr)[0]; own_face = pos[rf[ok]]; outer = ok == fr[rf[ok]]; pol = shapely.polygons(L[outer])
        for r in np.nonzero(~outer)[0]: f = own_face[r]; pol[f] = shapely.difference(pol[f], shapely.polygons(L[r]))
        bad = ~shapely.is_valid(pol); pol[bad] = shapely.make_valid(pol[bad])
        srt = np.argsort(grp, kind="stable"); cnt = np.bincount(grp, minlength=G); st = np.r_[0, np.cumsum(cnt)[:-1]]; geo = np.empty(G, object); one = cnt == 1; geo[one] = pol[srt[st[one]]]
        for g in np.nonzero(~one)[0]:
            m = pol[srt[st[g]:st[g] + cnt[g]]]
            try: geo[g] = shapely.union_all(m, grid_size=.01)
            except shapely.GEOSException: geo[g] = shapely.union_all(shapely.buffer(m, 0))
        geo = shapely.simplify(geo, .05); part, pg = shapely.get_parts(geo, return_index=True); pa = shapely.area(part); good = (shapely.get_type_id(part) == 3) & (pa >= SPECK); part, pg, pa = part[good], pg[good], pa[good]
        # hidden against a neighbour: a wall of another building facing the other way in (nearly) the same plane
        if len(part):
            bx = shapely.bounds(part); e0 = gn[pg] * gd[pg, None] + gt[pg] * bx[:, [0]]; e1 = gn[pg] * gd[pg, None] + gt[pg] * bx[:, [2]]
            line = shapely.linestrings(np.stack([e0, e1], 1)); i, k = shapely.STRtree(line).query(line, predicate="dwithin", distance=PARTY_M)
            m = (gb[pg[i]] != gb[pg[k]]) & ((gn[pg[i]] * gn[pg[k]]).sum(1) < -.985); i, k = i[m], k[m]
            if len(i):
                sh, si = shapely.get_coordinates(part[k], return_index=True); a_ = (gt[pg[k]] * gt[pg[i]]).sum(1); b_ = (gn[pg[k]] * gd[pg[k], None] * gt[pg[i]]).sum(1)
                moved = shapely.set_coordinates(part[k].copy(), np.column_stack([b_[si] + a_[si] * sh[:, 0], sh[:, 1]]))
                hid = np.bincount(i, shapely.area(shapely.intersection(part[i], shapely.make_valid(moved))), len(part)); see = hid < PARTY_SHARE * pa; part, pg = part[see], pg[see]
        if len(part):
            part = shapely.orient_polygons(part); R, ri = shapely.get_rings(part, return_index=True); xy, ci = shapely.get_coordinates(R, return_index=True)
            last = np.r_[ci[1:] != ci[:-1], True]; xy, ci = xy[~last], ci[~last]; g = pg[ri[ci]]
            P3 = np.column_stack([gn[g] * gd[g, None] + gt[g] * xy[:, [0]], xy[:, 1]]); out.append((gb[pg], np.zeros(len(pg), int), np.bincount(ri, minlength=len(part)), np.bincount(ci, minlength=len(R)), P3))
    F = [np.concatenate([o[k] for o in out]) for k in range(5)]
    return cut(F, info, tx, ty, K, ox, oy, k0, c0, M, tally), tally


def cut(F, info, tx, ty, K, ox, oy, k0, c0, M, tally):
    """faces -> whole numbers, sorted by building, split by tile"""
    fb, kind, nring, ringlen, P = F; base = np.array([i[1] for i in info])
    rf = np.repeat(np.arange(len(nring)), nring); cr = np.repeat(np.arange(len(ringlen)), ringlen); cb = fb[rf[cr]]
    X = np.round(np.column_stack([(P[:, 0] * k0 + c0[0] - ox[cb]) / K[cb], (P[:, 1] * k0 + c0[1] - oy[cb]) / K[cb], P[:, 2] - base[cb]]) * PER).astype(np.int64)
    # corners that fell together
    prev = np.arange(len(X)) - 1; rs = np.r_[0, np.cumsum(ringlen)[:-1]]; prev[rs] = rs + ringlen - 1; keep = (X != X[prev]).any(1); X, cr = X[keep], cr[keep]
    ringlen = np.bincount(cr, minlength=len(ringlen)); okr = ringlen >= 3; outer = np.r_[0, np.cumsum(nring)[:-1]]; okf = okr[outer]; okr &= okf[rf]
    X = X[okr[cr]]; nring = np.bincount(rf[okr], minlength=len(nring))[okf]; ringlen = ringlen[okr]; fb, kind = fb[okf], kind[okf]
    # sort the faces by building
    of = np.argsort(fb, kind="stable"); rs = np.r_[0, np.cumsum(ringlen)[:-1]]; fr = np.r_[0, np.cumsum(nring)[:-1]]
    ro = many(fr[of], nring[of]); co = many(rs[ro], ringlen[ro]); X = X[co]; ringlen = ringlen[ro]; nring = nring[of]; fb, kind = fb[of], kind[of]; tally["faces_out"] = len(fb)
    out = {}; T = tx * 100000 + ty
    for t in np.unique(T):
        bs = np.nonzero(T == t)[0]; num = np.full(len(info), -1); num[bs] = np.arange(len(bs)); f = num[fb] >= 0; r = np.repeat(f, nring); c = np.repeat(r, ringlen)
        x = X[c]
        if abs(x).max(initial=0) > 32000: # far outside a tile (a pier, a conveyor): cannot be stored
            far = np.unique(np.repeat(np.repeat(fb[f], nring[f]), ringlen[r])[(abs(x) > 32000).any(1)]); f &= ~np.isin(fb, far); r = np.repeat(f, nring); c = np.repeat(r, ringlen); x = X[c]; tally["too_far"] = tally.get("too_far", 0) + len(far)
        nf = np.bincount(num[fb[f]], minlength=len(bs)); foot, fl, fo = [], [], []
        for q, b in enumerate(bs):
            for ring in info[b][5]: foot.append(np.column_stack([(M[ring, 0] - ox[b]) / K[b], (M[ring, 1] - oy[b]) / K[b]])); fl.append(len(ring))
        cb = np.repeat(np.repeat(num[fb[f]], nring[f]), ringlen[r]); lo = np.full((len(bs), 2), 0.); hi = np.zeros(len(bs)); np.maximum.at(hi, cb, x[:, 2] / PER)
        cnt = np.maximum(np.bincount(cb, minlength=len(bs)), 1)
        for a in (0, 1): lo[:, a] = np.bincount(cb, x[:, a], len(bs)) / cnt / PER
        out[(int(t) // 100000, int(t) % 100000)] = dict(nf=nf, face=kind[f].astype("u1"), nring=nring[f].astype("u2"), ringlen=ringlen[r].astype("u2"), xyz=x.astype("i2"), mid=lo, top=hi,
            year=np.array([info[b][0] for b in bs]), base=base[bs], scan=np.array([info[b][2] for b in bs]), kas=np.array([info[b][3] for b in bs]), seed=np.array([info[b][4] for b in bs], "u4"),
            foot=(np.concatenate(foot) if foot else np.zeros((0, 2))).astype("f4"), footlen=np.array(fl, "i4"))
    return out


def many(start, n):
    """indices of runs: start[0]..start[0]+n[0]-1, start[1].."""
    e = np.cumsum(n); return np.repeat(start - np.r_[0, e[:-1]], n) + np.arange(e[-1] if len(e) else 0)
