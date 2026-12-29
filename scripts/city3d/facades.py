"""Bakes wall types ("kits") as repeating pictures with Blender Cycles: 4 bays by 4 floors each, seen straight on.
Per kit three passes: light from an overcast sky (with the rooms behind the windows), the sun from the left and from
the right (white walls), and where the glass is.   python facades.py OUT PX SAMPLES [kit ...]"""
import bpy, sys, math, random, os
OUT, PX, SPP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); ONLY = sys.argv[4:]
S = bpy.context.scene

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global S; S = bpy.context.scene
    S.render.engine = "CYCLES"; S.cycles.device = "CPU"; S.cycles.samples = SPP; S.cycles.use_denoising = True; S.cycles.max_bounces = 5
    S.render.resolution_x = S.render.resolution_y = PX; S.view_settings.view_transform = "Raw"; S.render.image_settings.file_format = "PNG"; S.render.image_settings.color_depth = "16"
    S.cycles.pixel_filter_type = "BLACKMAN_HARRIS"; S.render.threads_mode = "AUTO"

def nodes(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; b = t.nodes.get("Principled BSDF"); b.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in b.inputs: b.inputs["Specular IOR Level"].default_value = 0.15
    return m, t, b
def lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]; return [x / 12.92 if x < .04045 else ((x + .055) / 1.055) ** 2.4 for x in c] + [1]
def coord(t, sx=1, sz=1):
    g = t.nodes.new("ShaderNodeNewGeometry"); s = t.nodes.new("ShaderNodeSeparateXYZ"); c = t.nodes.new("ShaderNodeCombineXYZ"); a = t.nodes.new("ShaderNodeMath"); a.operation = "ADD"
    t.links.new(g.outputs["Position"], s.inputs[0]); t.links.new(s.outputs["X"], a.inputs[0]); t.links.new(s.outputs["Y"], a.inputs[1]); t.links.new(a.outputs[0], c.inputs[0]); t.links.new(s.outputs["Z"], c.inputs[1]); return c.outputs[0]
def weather(t, b, col, amount=.35, streak=True):
    """stains and shade differences on top of a colour"""
    P = t.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    n = t.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = .55; n.inputs["Detail"].default_value = 9; t.links.new(P, n.inputs["Vector"])
    mp = t.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (2.6, 2.6, .16); t.links.new(P, mp.inputs[0]); n2 = t.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 1.3; n2.inputs["Detail"].default_value = 6; t.links.new(mp.outputs[0], n2.inputs["Vector"])
    ad = t.nodes.new("ShaderNodeMath"); ad.operation = "MULTIPLY_ADD"; ad.inputs[1].default_value = .6 if streak else .1; t.links.new(n2.outputs[0], ad.inputs[0]); t.links.new(n.outputs[0], ad.inputs[2])
    r = t.nodes.new("ShaderNodeMapRange"); r.inputs[1].default_value = .45; r.inputs[2].default_value = 1.05; r.inputs[3].default_value = 1 - amount; r.inputs[4].default_value = 1 + amount * .45; t.links.new(ad.outputs[0], r.inputs[0])
    mx = t.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"; t.links.new(col, mx.inputs[0]); t.links.new(r.outputs[0], mx.inputs["Scale"]); t.links.new(mx.outputs[0], b.inputs["Base Color"])
def brick(name, c1, c2, mortar, w=.215, h=.075, amount=.35):
    m, t, b = nodes(name); br = t.nodes.new("ShaderNodeTexBrick"); br.inputs["Color1"].default_value = lin(c1); br.inputs["Color2"].default_value = lin(c2); br.inputs["Mortar"].default_value = lin(mortar)
    br.inputs["Scale"].default_value = 1; br.inputs["Brick Width"].default_value = w; br.inputs["Row Height"].default_value = h; br.inputs["Mortar Size"].default_value = min(.012, h * .09); br.inputs["Bias"].default_value = -.1
    t.links.new(coord(t), br.inputs["Vector"]); weather(t, b, br.outputs["Color"], amount); bp = t.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = .35; bp.inputs["Distance"].default_value = .01; bp.invert = True
    t.links.new(br.outputs["Fac"], bp.inputs["Height"]); t.links.new(bp.outputs[0], b.inputs["Normal"]); return m
def plain(name, c, rough=.8, metal=0, amount=.22, streak=True):
    m, t, b = nodes(name); v = t.nodes.new("ShaderNodeRGB"); v.outputs[0].default_value = lin(c); weather(t, b, v.outputs[0], amount, streak); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal; return m
def stone(name, c, c2, w=1.2, h=.5): return brick(name, c, c2, "#8d8676", w, h, .30)

class Kit:
    def __init__(s, bay, floor, seed=1): s.bay, s.floor, s.W, s.H, s.f, s.r = bay, floor, bay * 4, floor * 4, {}, random.Random(seed); s.glass = []
    def box(s, x0, x1, z0, z1, y0, y1, m):
        """y grows into the building; the wall face is y = 0"""
        s.f.setdefault(m, []).append((x0, x1, y0, y1, z0, z1))
    def pane(s, x0, x1, z0, z1, y): s.glass.append((x0, x1, y, z0, z1))
    def wall(s, holes, m, deep=.35):
        """a wall with rectangular holes: cut into strips"""
        zs = sorted({0, s.H, *[h[2] for h in holes], *[h[3] for h in holes]})
        for a, b in zip(zs, zs[1:]):
            row = sorted((h for h in holes if h[2] <= a + 1e-6 and h[3] >= b - 1e-6), key=lambda h: h[0]); x = 0
            for h in row:
                if h[0] > x + 1e-6: s.box(x, h[0], a, b, 0, deep, m)
                x = h[1]
            if x < s.W - 1e-6: s.box(x, s.W, a, b, 0, deep, m)
    def room(s, x0, x1, z0, z1, y, M, blind=.55, kind="blind", walls=True):
        """what one sees through a window: a dim room, sometimes a blind, curtain, or a lamp lit ceiling"""
        w, h, r = x1 - x0, z1 - z0, s.r
        back = r.choice([M["room1"], M["room2"], M["room3"]]); d = 2.4
        s.box(x0 - .3, x1 + .3, z0 - .3, z1 + .3, y + d, y + d + .1, back); 
        if walls: s.box(x0 - .35, x0 - .3, z0 - .3, z1 + .3, y + .1, y + d, back); s.box(x1 + .3, x1 + .35, z0 - .3, z1 + .3, y + .1, y + d, back)
        s.box(x0 - .3, x1 + .3, z1 + .3, z1 + .35, y + .1, y + d, M["ceil"]); s.box(x0 - .3, x1 + .3, z0 - .35, z0 - .3, y + .1, y + d, M["floor"])
        if r.random() < .30: s.box(x0 + .2 * w, x1 - .2 * w, z1 + .22, z1 + .28, y + .7, y + 1.0, M["lamp"])
        if r.random() < blind:
            k = r.choice([.25, .4, .55, .55, .8, 1.0]); c = M[r.choice(["blind1", "blind1", "blind2", "blind3"])]
            if kind == "curtain" and r.random() < .6:
                q = r.uniform(.15, .38) * w; s.box(x0, x0 + q, z0, z1, y + .12, y + .15, c); s.box(x1 - q, x1, z0, z1, y + .12, y + .15, c)
            else: s.box(x0, x1, z1 - k * h, z1, y + .10, y + .12, c)
    def build(s, white=False, mask=False):
        for o in list(bpy.data.objects): bpy.data.objects.remove(o)
        for me in list(bpy.data.meshes): bpy.data.meshes.remove(me)
        def mesh(name, boxes, mat, quads=None):
            v, f = [], []
            for x0, x1, y0, y1, z0, z1 in boxes:
                k = len(v); v += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
                f += [tuple(k + i for i in q) for q in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0))]
            for x0, x1, y, z0, z1 in quads or []: k = len(v); v += [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]; f.append((k, k + 1, k + 2, k + 3))
            me = bpy.data.meshes.new(name); me.from_pydata(v, [], f); me.materials.append(mat); me.update(); return me
        W = WHITE() if white or mask else None
        parts = [mesh("m", b, W or m) for m, b in s.f.items()]
        if mask: parts = [mesh("m", b, EMIT(0)) for b in s.f.values()] + [mesh("g", [], EMIT(1), s.glass)]
        elif white: parts.append(mesh("g", [], W, s.glass))
        for me in parts:
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    o = bpy.data.objects.new("o", me); o.location = (i * s.W, 0, j * s.H); S.collection.objects.link(o)
        cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); S.collection.objects.link(cam); S.camera = cam
        cam.data.type = "ORTHO"; cam.location = (s.W / 2, -20, s.H / 2); cam.rotation_euler = (math.pi / 2, 0, 0); big = max(s.W, s.H); cam.data.ortho_scale = big
        S.render.pixel_aspect_x = S.render.pixel_aspect_y = 1
        # a square picture of a tile that is not square: stretch the pixels
        if s.W >= s.H: S.render.pixel_aspect_y = 1; S.render.resolution_x = PX; S.render.resolution_y = max(8, round(PX * s.H / s.W))
        else: S.render.resolution_y = PX; S.render.resolution_x = max(8, round(PX * s.W / s.H))
def WHITE():
    m, t, b = nodes("white"); b.inputs["Base Color"].default_value = (1, 1, 1, 1); b.inputs["Roughness"].default_value = 1; b.inputs["Specular IOR Level"].default_value = 0; return m
def EMIT(k):
    m = bpy.data.materials.new("e"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); e = t.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (k, k, k, 1); o = t.nodes.new("ShaderNodeOutputMaterial"); t.links.new(e.outputs[0], o.inputs[0]); return m
def lamp(name):
    m = EMIT(1); n = [x for x in m.node_tree.nodes if x.type == "EMISSION"][0]; n.inputs[0].default_value = (1, .82, .6, 1); n.inputs[1].default_value = 2.2; return m
def mats():
    return dict(room1=plain("r1", "#8d857a"), room2=plain("r2", "#6d6a68"), room3=plain("r3", "#a39c8f"), ceil=plain("ce", "#c9c6c0"), floor=plain("fl", "#6b5442"), lamp=lamp("l"),
                blind1=plain("b1", "#d9d4c8"), blind2=plain("b2", "#b8b2a6"), blind3=plain("b3", "#8c8c8e"), white=plain("w", "#dedbd2", .5), dark=plain("d", "#26282b", .4), bronze=plain("bz", "#3b2f27", .35), alu=plain("al", "#a9adb0", .35), steel=plain("st", "#6f757a", .35), ac=plain("ac", "#9b9c98", .6))

def sash(k, M, x0, x1, z0, z1, y, m, rows=2, cols=1, t=.06, blind=.6, kind="blind"):
    """a framed window: frame, bars, glass, room"""
    k.box(x0, x0 + t, z0, z1, y - .04, y + .05, m); k.box(x1 - t, x1, z0, z1, y - .04, y + .05, m); k.box(x0, x1, z0, z0 + t, y - .05, y + .05, m); k.box(x0, x1, z1 - t, z1, y - .04, y + .05, m)
    for i in range(1, rows): z = z0 + (z1 - z0) * i / rows; k.box(x0, x1, z - t * .45, z + t * .45, y - .03, y + .05, m)
    for i in range(1, cols): x = x0 + (x1 - x0) * i / cols; k.box(x - t * .4, x + t * .4, z0, z1, y - .02, y + .05, m)
    k.pane(x0 + t, x1 - t, z0 + t, z1 - t, y + .02); k.room(x0, x1, z0, z1, y + .03, M, blind, kind)

KITS = {}
def kit(f): KITS[f.__name__] = f; return f
def punched(M, wall, trim, bay=3.0, floor=3.4, w=1.25, h=1.95, sill=.85, frame="white", ac=.0, lintel=True, rows=2, cols=1, pair=False, deep=.22, seed=1, band=0, bandm=None, kind="curtain"):
    k = Kit(bay, floor, seed); holes = []
    for j in range(4):
        for i in range(4):
            cx, z = (i + .5) * bay, j * floor + sill; xs = [(cx - w - .12, cx - .12), (cx + .12, cx + w + .12)] if pair else [(cx - w / 2, cx + w / 2)]
            for a, b in xs:
                holes.append((a, b, z, z + h)); sash(k, M, a, b, z, z + h, deep, M[frame], rows, cols, kind=kind)
                k.box(a - .10, b + .10, z - .14, z, -.09, deep, trim)
                if lintel: k.box(a - .14, b + .14, z + h, z + h + .26, -.03, .1, trim)
                if k.r.random() < ac: k.box(a + .2, b - .2, z + .02, z + .46, -.28, deep, M["ac"])
        if band: k.box(0, k.W, j * floor + band, j * floor + band + .22, -.07, .1, bandm or trim)
    k.wall(holes, wall); return k
def curtain(M, frame, bay=1.5, floor=3.9, sp=1.0, spm=None, mull=.09, out=.10, hbar=.08, cols=1, seed=2, blind=.35, slab=None):
    """glass wall: panes between mullions, a spandrel over every floor"""
    k = Kit(bay, floor, seed)
    for j in range(4):
        z = j * floor
        if spm: k.box(0, k.W, z, z + sp, .05, .3, spm)
        else: k.box(0, k.W, z, z + sp, .12, .3, M["steel"]); [k.pane(i * bay + mull / 2, (i + 1) * bay - mull / 2, z + hbar, z + sp - hbar / 2, .04) for i in range(4)]
        k.box(0, k.W, z, z + hbar, -out * .6, .12, frame); k.box(0, k.W, z + sp - hbar / 2, z + sp + hbar / 2, -out * .4, .12, frame)
        if slab: k.box(0, k.W, z, z + .34, -.35, .3, slab)
        for i in range(4):
            a, b = i * bay + mull / 2, (i + 1) * bay - mull / 2; k.pane(a, b, z + sp + hbar / 2, z + floor, .05)
            k.room(a, b, z + sp, z + floor - .1, .07, M, blind, "blind", False)
    for i in range(5): k.box(max(0, i * bay - mull / 2), min(k.W, i * bay + mull / 2), 0, k.H, -out, .14, frame)
    return k

@kit
def brick_red(M): return punched(M, brick("b", "#7c4334", "#90513d", "#a39482"), stone("s", "#b8ac96", "#ac9f88", 9, 9), seed=3, ac=.22, bay=2.9, band=0)
@kit
def brick_tan(M): return punched(M, brick("b", "#a98a68", "#b99a78", "#b3a690"), stone("s", "#cbbfa8", "#bfb299", 9, 9), seed=5, ac=.15, bay=3.1, w=1.35)
@kit
def brick_white(M): return punched(M, brick("b", "#cfcabd", "#c2bcae", "#b5afa2"), plain("s", "#c8c3b6"), seed=7, w=1.0, h=1.6, pair=True, bay=3.6, floor=3.0, sill=.9, ac=.12, lintel=False, frame="alu", rows=1, deep=.12, kind="blind")
@kit
def limestone(M):
    k = Kit(3.0, 3.8, 9); st = stone("s", "#c4b89f", "#b7aa90"); dk = plain("sp", "#5d5a52", .5); holes = []
    for i in range(4):
        a, b = i * 3 + .72, i * 3 + 2.28; holes.append((a, b, 0, k.H))
        for j in range(4):
            z = j * 3.8; k.box(a, b, z, z + 1.25, .22, .5, dk); k.box(a + .25, b - .25, z + .25, z + 1.0, .17, .3, dk); [k.box(a + .3 + q * .24, a + .36 + q * .24, z + .2, z + 1.05, .12, .3, dk) for q in range(5)]
            sash(k, M, a, b, z + 1.25, z + 3.8, .34, M["dark"], 2, 2, blind=.55)
        k.box(i * 3 - .3 + (0 if i else .3), i * 3 + .3, 0, k.H, -.18, .1, st)
    k.box(k.W - .3, k.W, 0, k.H, -.18, .1, st); k.wall(holes, st, .6); return k
@kit
def loft(M):
    k = Kit(3.4, 4.1, 11); st = plain("s", "#b5a88f"); br = brick("b", "#8b5a44", "#9a6850", "#a59a88"); holes = []
    for i in range(4):
        for j in range(4):
            a, b, z = i * 3.4 + .42, i * 3.4 + 2.98, j * 4.1 + .8; holes.append((a, b, z, z + 2.8)); sash(k, M, a, b, z, z + 2.8, .30, M["dark"], 3, 3, .07, .3); k.box(a - .1, b + .1, z - .18, z, -.14, .3, st)
    for j in range(4): k.box(0, k.W, j * 4.1 + 3.6, j * 4.1 + 3.95, -.16, .1, st); k.box(0, k.W, j * 4.1 + 3.95, j * 4.1 + 4.05, -.26, .1, st)
    k.wall(holes, br, .5); return k
@kit
def concrete_grid(M):
    k = Kit(1.8, 3.7, 13); c = plain("c", "#b3aea2", amount=.3); holes = []
    for i in range(4):
        for j in range(4):
            a, b, z = i * 1.8 + .28, i * 1.8 + 1.52, j * 3.7 + .95; holes.append((a, b, z, z + 2.35)); sash(k, M, a, b, z, z + 2.35, .52, M["bronze"], 1, 1, .05, .5)
            k.box(a, b, z - .06, z, .1, .6, c)
    k.wall(holes, c, .7); return k
@kit
def ribbon(M):
    k = Kit(1.6, 3.8, 15); c = plain("c", "#c3bfb4", amount=.25); holes = []
    for j in range(4):
        z = j * 3.8 + 1.35; holes.append((0, k.W, z, z + 1.95)); k.box(0, k.W, j * 3.8 + 1.0, j * 3.8 + 1.02, -.004, .02, M["dark"])
        for i in range(4):
            a, b = i * 1.6 + .03, i * 1.6 + 1.57; k.pane(a, b, z + .05, z + 1.9, .15); k.room(a, b, z, z + 1.95, .17, M, .5, "blind", False); k.box(i * 1.6 - .03 if i else 0, i * 1.6 + .03, z, z + 1.95, .06, .2, M["alu"])
        k.box(k.W - .03, k.W, z, z + 1.95, .06, .2, M["alu"]); k.box(0, k.W, z, z + .05, .04, .2, M["alu"]); k.box(0, k.W, z + 1.9, z + 1.95, .04, .2, M["alu"])
    k.wall(holes, c, .4); return k
@kit
def glass_blue(M): return curtain(M, M["steel"], 1.5, 3.9, .95, None, .07, .08, seed=17)
@kit
def glass_dark(M): return curtain(M, M["bronze"], 1.45, 3.8, .9, plain("sp", "#2b2420", .4), .10, .22, seed=19, blind=.45)
@kit
def glass_silver(M): return curtain(M, M["alu"], 1.5, 4.0, 1.1, plain("sp", "#8f979c", .35), .12, .16, seed=21)
@kit
def glass_home(M):
    k = curtain(M, M["alu"], 1.7, 3.3, .5, None, .06, .05, seed=23, blind=.6, slab=plain("sl", "#c9c7c0")); return k
@kit
def shop(M):
    k = Kit(3.6, 5.0, 25); fr = plain("f", "#2d3033", .4); st = stone("s", "#8c867b", "#807a6f", 1.0, .5); aw = ["#7a2626", "#24483a", "#2b3550", "#1d1d1f", "#8c8577", "#a8843a"]; sg = ["#e6e1d5", "#1c1c1e", "#7d1f1f", "#1f3a5f", "#d8d3c6", "#c7a24a"]; holes = []
    for j in range(4):
        for i in range(4):
            a, b, z = i * 3.6 + .22, i * 3.6 + 3.38, j * 5; holes.append((a, b, z + .35, z + 3.4)); kd = k.r.random()
            sash(k, M, a, b, z + .35, z + 3.4, .25, fr, 1, 2 if kd < .6 else 3, .07, .12); k.box(a + .1, b - .1, z + 3.5, z + 4.25, -.10, .1, plain("sg%d%d" % (i, j), k.r.choice(sg), amount=.1))
            if kd < .45:
                q = plain("aw%d%d" % (i, j), k.r.choice(aw), amount=.15); [k.box(a, b, z + 3.4 - t * .09, z + 3.4 - t * .09 + .1, -.12 - t * .13, -.0 - t * .13, q) for t in range(8)]
        k.box(0, k.W, j * 5 + 4.7, j * 5 + 5, -.12, .1, st)
    k.wall(holes, st, .5); return k
@kit
def stock_brick(M): return punched(M, brick("b", "#a18a5f", "#b59c70", "#a89f8a"), plain("s", "#e2ddd0"), bay=2.7, floor=3.2, w=1.05, h=1.9, seed=27, rows=2, cols=2, deep=.12)
@kit
def portland(M): return punched(M, stone("b", "#cfc9ba", "#c2bbab", 1.0, .42), plain("s", "#d9d4c7"), bay=3.1, floor=3.8, w=1.3, h=2.35, seed=29, rows=2, cols=2, deep=.28, band=3.45)
@kit
def mansion_red(M): return punched(M, brick("b", "#8a3b2c", "#994636", "#9d8b7c"), plain("s", "#ddd5c4"), bay=2.8, floor=3.3, w=1.35, h=2.0, seed=31, rows=2, cols=2, deep=.15, band=3.0)
@kit
def council(M):
    k = Kit(3.3, 2.8, 33); br = brick("b", "#7d5c49", "#8b6853", "#99907f"); c = plain("c", "#aaa69b", amount=.35); holes = []
    for i in range(4):
        for j in range(4):
            z = j * 2.8
            if i % 2: holes.append((i * 3.3 + .15, i * 3.3 + 3.15, z + .25, z + 2.6)); k.box(i * 3.3 + .1, i * 3.3 + 3.2, z + .2, z + 1.25, -.1, .02, c); sash(k, M, i * 3.3 + .5, i * 3.3 + 2.8, z + .3, z + 2.5, 1.2, M["white"], 1, 3, .07, .5, "curtain"); k.box(i * 3.3 + .15, i * 3.3 + 3.15, z + 2.6, z + 2.65, 0, 1.4, c); k.box(i * 3.3 + .15, i * 3.3 + .5, z + .2, z + 2.6, 1.2, 1.4, br); k.box(i * 3.3 + 2.8, i * 3.3 + 3.15, z + .2, z + 2.6, 1.2, 1.4, br)
            else: a = i * 3.3 + .75; holes.append((a, a + 1.8, z + .9, z + 2.2)); sash(k, M, a, a + 1.8, z + .9, z + 2.2, .1, M["white"], 1, 2, .06, .6, "curtain")
    for j in range(4): k.box(0, k.W, j * 2.8, j * 2.8 + .22, -.02, .1, c)
    k.wall(holes, br, .3); return k
@kit
def new_brick(M): return punched(M, brick("b", "#8d7a68", "#9c8875", "#a59b8c"), M["dark"], bay=2.6, floor=3.1, w=1.35, h=2.3, sill=.45, seed=35, rows=1, cols=1, deep=.32, frame="dark", lintel=False)
@kit
def blank_brick(M): k = Kit(3, 3.4, 37); k.wall([], brick("b", "#80503e", "#8e5c48", "#9c9080", amount=.5)); return k
@kit
def shed(M):
    k = Kit(3, 3.4, 39); m = plain("m", "#a7a9a6", .5, amount=.3); k.wall([], m); [k.box(i * .3, i * .3 + .12, 0, k.H, -.05, .02, m) for i in range(40)]; return k

def strips(M, st, bay, floor, frame, spand, seed, sp=1.3, w=1.35, gap=.55, rows=2):
    """stone piers with pairs of window strips running up between them: dark metal over each floor, bright edges"""
    k = Kit(bay, floor, seed); holes = []
    for i in range(4):
        c = (i + .5) * bay
        for a, b in ((c - gap / 2 - w, c - gap / 2), (c + gap / 2, c + gap / 2 + w)):
            holes.append((a, b, 0, k.H))
            for x in (a, b - .07): k.box(x, x + .07, 0, k.H, .02, .5, M["alu"])
            for j in range(4):
                z = j * floor; k.box(a, b, z, z + sp, .16, .5, spand); [k.box(a + .22 + q * (w - .5) / 4, a + .27 + q * (w - .5) / 4, z + .12, z + sp - .12, .10, .3, spand) for q in range(5)]; k.box(a + .1, b - .1, z + .42, z + .5, .08, .3, spand)
                sash(k, M, a + .07, b - .07, z + sp, z + floor, .30, frame, rows, 1, .06, .5)
        k.box(c - gap / 2 + .04, c + gap / 2 - .04, 0, k.H, -.08, .1, st)
    k.wall(holes, st, .6); return k
@kit
def empire(M): return strips(M, stone("s", "#c9bda2", "#bdb094", 1.5, .61), 5.9, 3.66, plain("fr", "#5a2c26", .5), plain("sp", "#6d7072", .4, .5), 41)
@kit
def empire_base(M): return strips(M, stone("s", "#c4b698", "#b6a88b", 1.8, .7), 5.9, 5.6, M["bronze"], plain("sp", "#4f5254", .4, .5), 43, 1.5, 1.7, .5, 3)
@kit
def steel_mast(M):
    k = Kit(2.4, 4.0, 45); m = plain("m", "#aeb4b7", .4, .3, amount=.18); holes = []
    for i in range(4):
        a, b = i * 2.4 + .62, i * 2.4 + 1.78; holes.append((a, b, 0, k.H)); [k.box(x, x + .08, 0, k.H, -.14, .2, m) for x in (a - .2, b + .12, i * 2.4 + .02, i * 2.4 + 2.3)]
        for j in range(4):
            z = j * 4.0; k.pane(a, b, z + .12, z + 3.95, .12); k.room(a, b, z + .1, z + 4, .14, M, .1, "blind", False); k.box(a, b, z - .0, z + .12, .02, .2, m); k.box(a, b, z + 2.0, z + 2.05, .04, .2, m)
    for j in range(4): k.box(0, k.W, j * 4.0, j * 4.0 + .05, -.03, .1, m)
    k.wall(holes, m, .3); return k

@kit
def ribs(M):
    """standing-seam stainless steel"""
    k = Kit(3.0, 4.4, 47); m = plain("m", "#a3a8aa", .35, .35, amount=.25)
    for q in range(32): k.box(q * .375, q * .375 + .07, 0, k.H, -.09, .05, m)
    for j in range(4): k.box(0, k.W, j * 4.4, j * 4.4 + .08, -.05, .1, m)
    k.wall([], m, .25); return k

@kit
def pale_bands(M):
    """One Vanderbilt: clear glass, a band of pale glazed terracotta over every floor, thin mullions"""
    return curtain(M, M["alu"], 1.5, 4.8, 1.25, plain("sp", "#c9d0d3", .3, amount=.12), .07, .12, .05, seed=49, blind=.22)
@kit
def bronze_fins(M):
    """270 Park Avenue: dark glass between deep bronze fins, a bronze band at every floor"""
    br = plain("bf", "#7a6349", .4, .3, amount=.15)
    k = curtain(M, br, 1.5, 5.4, 1.35, plain("sp", "#40342a", .4, amount=.12), .20, .42, .07, seed=51, blind=.18)
    for j in range(4): k.box(0, k.W, j * 5.4 + 1.2, j * 5.4 + 1.38, -.12, .12, br)
    return k

def arched(k, M, cx, w, z0, z1, y, m, frame, pointed=False, seen=True, cols=3, bar=.9):
    """a window with a round or pointed head: the hole is cut square and its corners filled with stone in thin steps"""
    a, b, r, n = cx - w / 2, cx + w / 2, w * (.95 if pointed else .5), 14
    for q in range(n):
        u0, u1 = (q / n, (q + 1) / n)  # up the head, 0 to 1
        half = w / 2 * (1 - ((u0 + u1) / 2) ** 1.7) if pointed else w / 2 * math.sqrt(max(0, 1 - ((u0 + u1) / 2) ** 2))
        lo, hi = z1 - r + r * u0, z1 - r + r * u1
        k.box(a, cx - half, lo, hi, .0, y + .1, m); k.box(cx + half, b, lo, hi, .0, y + .1, m)
    if seen: sash(k, M, a, b, z0, z1, y, frame, max(2, round((z1 - z0) / bar)), cols, .07, .0)
    else: k.box(a, b, z0, z1, y, y + .1, m)
    return a, b, z0, z1
@kit
def cathedral(M):
    """St Paul's: Portland stone in two orders, paired pilasters, a tall round headed window, a blind niche with a gable over it"""
    k = Kit(6.2, 14.0, 53); st = stone("s", "#cfc9ba", "#c4bdad", 1.5, .55); tr = plain("t", "#d9d4c7"); holes = []
    for j in range(4):
        z = j * 14.0
        for i in range(4):
            c = (i + .5) * 6.2
            holes.append(arched(k, M, c, 2.1, z + 1.9, z + 6.3, .55, st, M["dark"])); holes.append(arched(k, M, c, 1.5, z + 9.0, z + 11.6, .5, st, M["dark"], seen=False))
            for e in (-1, 1):
                for o in (2.45, 1.72): k.box(c + e * o - .27, c + e * o + .27, z + .9, z + 6.9, -.24, .1, tr); k.box(c + e * o - .34, c + e * o + .34, z + 6.5, z + 6.95, -.32, .1, tr); k.box(c + e * o - .25, c + e * o + .25, z + 8.2, z + 12.4, -.20, .1, tr); k.box(c + e * o - .32, c + e * o + .32, z + 12.0, z + 12.45, -.27, .1, tr)
                k.box(c + e * 1.12 - .12, c + e * 1.12 + .12, z + 1.7, z + 5.5, -.12, .1, tr)
            for q in range(6): k.box(c - 1.25 + q * .2, c + 1.25 - q * .2, z + 11.75 + q * .09, z + 11.84 + q * .09, -.26, .1, tr)
            k.box(c - 1.25, c + 1.25, z + 1.5, z + 1.75, -.22, .1, tr)
        for lo, hi, out in ((0, .8, .18), (7.0, 7.25, .2), (7.6, 7.95, .5), (12.5, 12.8, .2), (13.2, 13.6, .6)): k.box(0, k.W, z + lo, z + hi, -out, .1, tr)
        for q in range(48): k.box(q * k.W / 48 + .1, q * k.W / 48 + .34, z + 13.0, z + 13.2, -.4, .1, tr)
    k.wall(holes, st, .9); return k
@kit
def gothic(M):
    """the Palace of Westminster: honey stone, a buttress a bay, pointed windows in pairs, carved panels between the floors"""
    k = Kit(3.4, 7.2, 55); st = stone("s", "#c6ad7f", "#b89f72", 1.1, .4); tr = plain("t", "#d0b88a", amount=.35); holes = []
    for j in range(4):
        z = j * 7.2
        for i in range(4):
            c = (i + .5) * 3.4
            for e in (-1, 1): holes.append(arched(k, M, c + e * .58, .98, z + 1.9, z + 6.2, .32, st, tr, True, cols=2, bar=1.6))
            for q in range(6): x = c - 1.05 + q * .42; k.box(x - .05, x + .05, z + .35, z + 1.6, -.10, .1, tr)
        for i in range(4): k.box(i * 3.4 - .3, i * 3.4 + .3, z, z + 7.2, -.42, .1, tr); k.box(i * 3.4 - .1, i * 3.4 + .1, z + 1.8, z + 6.6, -.50, .1, tr)
        for lo, hi, out in ((0, .25, .3), (1.6, 1.8, .25), (6.6, 6.75, .22), (6.95, 7.2, .3)): k.box(0, k.W, z + lo, z + hi, -out, .1, tr)
    k.wall(holes, st, .6); return k

def world(col, strength=1, grad=False):
    w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; t = w.node_tree; b = t.nodes["Background"]; b.inputs[1].default_value = strength; b.inputs[0].default_value = (*col, 1)
    if grad:
        g = t.nodes.new("ShaderNodeTexCoord"); s = t.nodes.new("ShaderNodeSeparateXYZ"); r = t.nodes.new("ShaderNodeMapRange"); r.inputs[1].default_value = -.25; r.inputs[2].default_value = .9; r.inputs[3].default_value = .42; r.inputs[4].default_value = 1.25
        t.links.new(g.outputs["Generated"], s.inputs[0]); t.links.new(s.outputs["Z"], r.inputs[0]); t.links.new(r.outputs[0], b.inputs[0])
def shot(path): S.render.filepath = path; bpy.ops.render.render(write_still=True)
import json
meta = {}
for name, f in KITS.items():
    if ONLY and name not in ONLY: continue
    reset(); k = f(mats()); base = os.path.join(OUT, name)
    k.build(); world((1, 1, 1), 1, True); shot(base + "_sky.png")
    S.cycles.samples = 16; S.cycles.use_denoising = False; k.build(mask=True); world((0, 0, 0), 0); shot(base + "_glass.png")
    S.cycles.samples = max(24, SPP // 2); S.cycles.max_bounces = 0
    for side, sx in (("l", -1), ("r", 1)):
        k.build(white=True); world((0, 0, 0), 0); L = bpy.data.lights.new("s", "SUN"); L.energy = math.pi; L.angle = .009; o = bpy.data.objects.new("s", L); S.collection.objects.link(o)
        # sun 45 degrees up and 45 degrees to the side of the wall
        o.rotation_euler = (math.radians(45), 0, math.atan2(sx, 1)); shot(base + f"_sun{side}.png")
    meta[name] = [k.bay, k.floor]; print("KIT", name, flush=True)
json.dump(meta, open(os.path.join(OUT, "meta_%s.json" % (ONLY[0] if ONLY else "all")), "w"))
