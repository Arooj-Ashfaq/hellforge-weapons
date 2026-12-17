"""Builds the Hellforge weapons. Run: python build.py  (needs the `bpy` module).
+X is forward, +Z is up, units are metres, origin is at the pistol grip."""
import bpy, bmesh, math, os, numpy as np
from mathutils import Vector, Matrix
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = Vector

# ---------- textures and materials ----------
def noise(n, cells, rng):
    g = rng.random((cells, cells))
    x = np.arange(n) * cells / n
    i = x.astype(int); f = x - i; f = f*f*(3-2*f); j = (i+1) % cells
    a = g[i][:, i]*(1-f) + g[i][:, j]*f
    b = g[j][:, i]*(1-f) + g[j][:, j]*f
    return a*(1-f[:, None]) + b*f[:, None]

def fbm(n, base, rng):
    return sum(noise(n, base*2**k, rng)*0.5**k for k in range(5)) / 1.9375

def image(name, rgb, data=False):
    n = rgb.shape[0]
    im = bpy.data.images.new(name, n, n, alpha=True)
    if data: im.colorspace_settings.name = "Non-Color"
    px = np.ones((n, n, 4), np.float32); px[..., :3] = np.clip(rgb, 0, 1)
    im.pixels.foreach_set(px.ravel())
    im.filepath_raw = os.path.join(ROOT, "textures", name + ".png")
    im.file_format = "PNG"; im.save(); im.pack()
    return im

def material(name, c1, c2, metal, rough, bump, scale=4, seed=1):
    rng = np.random.default_rng(seed); n = 1024
    a = fbm(n, scale, rng); b = fbm(n, scale*4, rng)
    t = np.clip((a-0.4)*3, 0, 1)[..., None]
    col = np.array(c1)*(1-t) + np.array(c2)*t
    col = col*(0.75 + 0.5*b[..., None])
    rg = np.clip(rough + (a-0.5)*0.5, 0.05, 1)
    h = b*bump*n/40
    nx = -(np.roll(h, -1, 1)-np.roll(h, 1, 1))/2
    ny = -(np.roll(h, -1, 0)-np.roll(h, 1, 0))/2
    nm = np.dstack([nx, ny, np.ones_like(nx)]); nm /= np.linalg.norm(nm, axis=2)[..., None]
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; p = nt.nodes["Principled BSDF"]
    def tex(img):
        t_ = nt.nodes.new("ShaderNodeTexImage"); t_.image = img; return t_
    nt.links.new(tex(image(f"T_{name}_BaseColor", col)).outputs[0], p.inputs["Base Color"])
    nt.links.new(tex(image(f"T_{name}_Roughness", np.dstack([rg]*3), True)).outputs[0], p.inputs["Roughness"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tex(image(f"T_{name}_Normal", nm*0.5+0.5, True)).outputs[0], nmap.inputs["Color"])
    nt.links.new(nmap.outputs[0], p.inputs["Normal"])
    p.inputs["Metallic"].default_value = metal
    return m

def emissive(name, color, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Emission Color"].default_value = (*color, 1)
    p.inputs["Emission Strength"].default_value = strength
    return m

# ---------- geometry ----------
def finish(name, bm, mat, bevel=0.0):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    me.materials.append(mat)
    if bevel:
        md = o.modifiers.new("bevel", "BEVEL"); md.width = bevel; md.segments = 2
        md.limit_method = "ANGLE"; md.angle_limit = math.radians(35)
    return o

def prism(pts, w, mat, y=0, bevel=0.006):
    """Extrude an (x,z) side profile to width w."""
    bm = bmesh.new()
    a = [bm.verts.new((x, y-w/2, z)) for x, z in pts]
    b = [bm.verts.new((x, y+w/2, z)) for x, z in pts]
    n = len(pts)
    bm.faces.new(a); bm.faces.new(b[::-1])
    for i in range(n): bm.faces.new((a[i], a[(i+1)%n], b[(i+1)%n], b[i]))
    return finish("prism", bm, mat, bevel)

def cyl(p1, p2, r1, mat, r2=None, seg=24, bevel=0.003):
    p1, p2 = V(p1), V(p2); d = p2-p1
    bm = bmesh.new()
    M = Matrix.Translation((p1+p2)/2) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1,
                          radius2=r1 if r2 is None else r2, depth=d.length, matrix=M)
    return finish("cyl", bm, mat, bevel if (r2 is None or r2 > 0.001) else 0)

def tube(points, r0, r1, mat, seg=12, ridges=0.0, samples=28):
    """Tapered Catmull-Rom tube: horns, ribs, cables."""
    P = [V(p) for p in points]; P = [2*P[0]-P[1]] + P + [2*P[-1]-P[-2]]
    path = []
    for s in range(samples+1):
        u = s/samples*(len(P)-3); i = min(int(u), len(P)-4); t = u-i
        a, b, c, d = P[i:i+4]
        path.append(0.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    bm = bmesh.new(); rings = []; nrm = None
    for s, p in enumerate(path):
        tan = (path[min(s+1, samples)]-path[max(s-1, 0)]).normalized()
        nrm = tan.orthogonal() if nrm is None else (nrm - tan*nrm.dot(tan))
        nrm.normalize(); bi = tan.cross(nrm)
        r = r0 + (r1-r0)*s/samples
        r *= 1 + ridges*(1 if s % 2 else -1)
        rings.append([bm.verts.new(p + (nrm*math.cos(k/seg*math.tau)+bi*math.sin(k/seg*math.tau))*r) for k in range(seg)])
    for A, B in zip(rings, rings[1:]):
        for k in range(seg): bm.faces.new((A[k], A[(k+1)%seg], B[(k+1)%seg], B[k]))
    bm.faces.new(rings[0][::-1]); bm.faces.new(rings[-1])
    return finish("tube", bm, mat)

def spike(base, tip, r, mat):
    return cyl(base, tip, r, mat, r2=0.0, seg=8)

def join(name, objs, pivot=(0, 0, 0)):
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        if o.modifiers:
            me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data = me
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = objs[0]; o.name = o.data.name = name
    o.data.transform(Matrix.Translation(-V(pivot))); o.location = V(pivot)
    # box-projected UVs so the tiling textures apply at a constant texel density
    me = o.data
    while me.uv_layers: me.uv_layers.remove(me.uv_layers[0])
    uv = me.uv_layers.new(name="UVMap")
    for f in me.polygons:
        n = f.normal; ax = max(range(3), key=lambda i: abs(n[i]))
        i, j = [k for k in range(3) if k != ax]
        for li in f.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (co[i]*3, co[j]*3)
    bpy.ops.object.shade_auto_smooth(angle=math.radians(35))
    return o

def sculpt(objs, mat, voxel=0.0045, disp=0.006, tris=2600):
    """Fuse rough blocks into one organic bone piece: remesh, pit, then decimate."""
    o = join_raw(objs)
    md = o.modifiers.new("remesh", "REMESH"); md.mode = "VOXEL"; md.voxel_size = voxel
    md = o.modifiers.new("smooth", "SMOOTH"); md.factor = 0.6; md.iterations = 6
    tx = bpy.data.textures.new("pits", "CLOUDS"); tx.noise_scale = 0.028; tx.noise_depth = 3
    md = o.modifiers.new("disp", "DISPLACE"); md.texture = tx; md.strength = disp; md.mid_level = 0.5
    dg = bpy.context.evaluated_depsgraph_get()
    n = len(o.evaluated_get(dg).to_mesh().polygons)*2
    md = o.modifiers.new("dec", "DECIMATE"); md.ratio = min(1, tris/max(n, 1))
    return o

def join_raw(objs):
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data = me
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    return objs[0]

def rivets(pts, y, mat, r=0.0075):
    return [cyl((x, s*(y-0.004), z), (x, s*(y+0.006), z), r, mat, r2=r*0.6, seg=8, bevel=0)
            for s in (-1, 1) for x, z in pts]

def trim(pts, y, mat, r=0.0045):
    """Raised bronze edging along a side outline, both sides."""
    return [cyl((a[0], s*y, a[1]), (b[0], s*y, b[1]), r, mat, seg=6, bevel=0)
            for s in (-1, 1) for a, b in zip(pts, pts[1:]+pts[:1])]

def runes(x0, z, y, n, h, mat):
    """Hand-designed demon sigils, coordinates in units of glyph height."""
    ring = [(0.32*math.cos(i*math.tau/10), 0.32*math.sin(i*math.tau/10)) for i in range(11)]
    glyphs = [[[(-.3,.4),(.3,.4),(0,-.1),(-.3,.4)], [(0,-.1),(0,-.5)]],            # fanged eye
              [ring, [(0,.5),(0,-.5)]],                                            # pierced ring
              [[(-.3,.5),(-.2,.05),(.2,.05),(.3,.5)], [(0,.5),(0,-.5)]],           # trident
              [[(-.3,-.5),(0,.5),(.3,-.5)], [(-.3,-.05),(.3,-.05)], [(0,-.2),(0,-.5)]]]
    out = []
    for k in range(n):
        cx = x0 + k*h*0.9
        for line in glyphs[k % len(glyphs)]:
            for s in (-1, 1):
                out += [cyl((cx+a[0]*h, s*y, z+a[1]*h), (cx+c[0]*h, s*y, z+c[1]*h), h*0.06, mat, seg=6, bevel=0)
                        for a, c in zip(line, line[1:])]
    return out

def socket(name, loc, parent):
    e = bpy.data.objects.new("SOCKET_"+name, None); e.empty_display_size = 0.03
    bpy.context.scene.collection.objects.link(e)
    e.parent = parent; e.location = V(loc) - parent.location

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return dict(
        iron=material("BlackIron", (0.045,0.04,0.04), (0.14,0.07,0.04), 1.0, 0.42, 0.5, seed=1),
        steel=material("WornSteel", (0.32,0.29,0.26), (0.16,0.11,0.08), 1.0, 0.32, 0.3, seed=2),
        bone=material("Bone", (0.62,0.52,0.35), (0.27,0.17,0.09), 0.0, 0.55, 0.8, scale=8, seed=3),
        flesh=material("HellHide", (0.22,0.025,0.02), (0.06,0.008,0.01), 0.0, 0.48, 1.6, scale=16, seed=4),
        bronze=material("Bronze", (0.42,0.22,0.07), (0.12,0.075,0.035), 1.0, 0.36, 0.4, seed=5),
        fire=emissive("Hellfire", (1.0, 0.09, 0.002), 2.2))

def teeth(x0, x1, z, y, n, h, m, z1=None):
    z0 = z
    out = []
    for s in (-1, 1):
        for i in range(n):
            z = z0 if z1 is None else z0 + (z1-z0)*i/(n-1)
            x = x0 + (x1-x0)*i/(n-1); k = 1.5 if i == n-1 else 1.0
            out.append(spike((x, s*y, z), (x+0.008, s*y, z+h*k), abs(h)*0.22, m))
    return out

def grip(m):
    g = [prism([(-0.06,0.03),(0.035,0.03),(-0.005,-0.09),(-0.03,-0.17),(-0.11,-0.165),(-0.095,-0.08)], 0.056, m["flesh"], bevel=0.014)]
    for i in range(5):
        z = -0.035-i*0.026; x = -0.022-i*0.0095
        g.append(tube([(x-0.036,-0.03,z-0.009),(x,-0.035,z),(x+0.035,0,z+0.006),(x,0.035,z),(x-0.036,0.03,z-0.009)], 0.0055, 0.0055, m["iron"], seg=8))
    g.append(prism([(-0.12,-0.165),(-0.022,-0.17),(-0.03,-0.195),(-0.125,-0.188)], 0.068, m["iron"]))
    g.append(tube([(0.02,0,0.005),(0.085,0,-0.01),(0.08,0,-0.07),(-0.012,0,-0.082)], 0.008, 0.008, m["iron"]))
    return g

def trigger(m, name):
    return join(name, [tube([(0.022,0,0.012),(0.028,0,-0.02),(0.045,0,-0.052)], 0.009, 0.003, m["bone"])], (0.022,0,0.012))

# ---------- SMG: "Ripper" ----------
def smg():
    m = reset(); I, S, B, F, G = (m[k] for k in ("iron","steel","bone","flesh","fire"))
    o = grip(m)
    o += [prism([(-0.16,0.02),(0.20,0.02),(0.23,0.06),(0.23,0.15),(0.17,0.175),(-0.12,0.175),(-0.16,0.13)], 0.10, I, bevel=0.012)]
    o += [prism([(-0.13,0.155),(0.16,0.155),(0.13,0.198),(-0.10,0.198)], 0.066, S)]
    for i in range(7):   # spine
        x = -0.095+i*0.037
        o.append(spike((x,0,0.19), (x-0.035,0,0.245-abs(i-3)*0.004), 0.015, B))
    # barrel, burning core and vented shroud
    o += [cyl((0.22,0,0.10),(0.47,0,0.10),0.026,G), cyl((0.23,0,0.10),(0.265,0,0.10),0.066,S)]
    for x in (0.29,0.33,0.37,0.41):
        o.append(cyl((x,0,0.10),(x+0.018,0,0.10),0.056,I))
    for a in range(6):
        t = a/6*math.tau+math.pi/6; dy, dz = 0.05*math.cos(t), 0.05*math.sin(t)
        o.append(cyl((0.25,dy,0.10+dz),(0.44,dy,0.10+dz),0.009,I,seg=8))
    # sculpted maw muzzle
    up = [prism([(0.43,0.11),(0.55,0.125),(0.575,0.15),(0.50,0.18),(0.43,0.17)], 0.098, B, bevel=0.018),
          cyl((0.548,0,0.148),(0.585,0,0.135),0.022,B)]
    for q in (-1,1):
        up.append(tube([(0.56,q*0.02,0.162),(0.50,q*0.05,0.181),(0.44,q*0.05,0.176)],0.012,0.019,B))
        up.append(tube([(0.54,q*0.04,0.128),(0.49,q*0.053,0.132),(0.43,q*0.046,0.12)],0.010,0.016,B))
    o += [sculpt(up, B), sculpt([prism([(0.43,0.09),(0.53,0.058),(0.56,0.038),(0.47,0.02),(0.43,0.04)], 0.082, B, bevel=0.014)]
          + [tube([(0.555,q*0.015,0.045),(0.49,q*0.042,0.045),(0.43,q*0.045,0.07)],0.010,0.016,B) for q in (-1,1)], B, tris=1400),
          cyl((0.43,0,0.10),(0.50,0,0.10),0.044,I), cyl((0.498,0,0.10),(0.503,0,0.10),0.030,G)]
    o += rivets([(-0.14,0.04),(0.0,0.035),(0.14,0.035),(0.215,0.14),(-0.10,0.16),(0.17,0.16)], 0.05, m["bronze"])
    o += trim([(-0.16,0.02),(0.20,0.02),(0.23,0.06),(0.23,0.15),(0.17,0.175),(-0.12,0.175),(-0.16,0.13)], 0.049, m["bronze"])
    o += runes(-0.04, 0.124, 0.061, 5, 0.022, G)
    for x in (0.252,0.438):
        o.append(cyl((x,0,0.10),(x+0.012,0,0.10),0.064,m["bronze"]))
    o += teeth(0.455,0.545,0.12,0.042,4,-0.032,B) + teeth(0.46,0.525,0.062,0.036,3,0.028,B)
    for s in (-1,1):
        o += [prism([(0.465,0.148),(0.51,0.156),(0.505,0.168),(0.47,0.165)], 0.006, G, y=s*0.054, bevel=0),
              tube([(0.47,s*0.04,0.172),(0.40,s*0.085,0.215),(0.30,s*0.10,0.215),(0.23,s*0.085,0.175)],0.022,0.002,B,ridges=0.06),
              tube([(0.20,s*0.055,0.04),(0.08,s*0.064,0.03),(-0.05,s*0.064,0.07),(-0.14,s*0.052,0.13)],0.014,0.009,F,ridges=0.12),
              prism([(-0.075,0.09),(0.12,0.09),(0.165,0.125),(0.11,0.15),(-0.07,0.145)], 0.012, S, y=s*0.052)]
        for x in (-0.135,0.195):
            o.append(cyl((x,s*0.045,0.10),(x,s*0.062,0.10),0.014,S,seg=8))
    # stock
    o += [tube([(-0.14,0,0.14),(-0.23,0,0.15),(-0.33,0,0.12)],0.026,0.022,B,ridges=0.10),
          tube([(-0.14,0,0.05),(-0.24,0,0.02),(-0.33,0,0.015)],0.018,0.016,I),
          prism([(-0.36,0.165),(-0.315,0.15),(-0.305,0.0),(-0.35,-0.045),(-0.375,0.02)], 0.07, I, bevel=0.012),
          spike((-0.345,0,-0.03),(-0.30,0,-0.085),0.022,B)]
    o += [prism([(0.085,0.03),(0.185,0.03),(0.19,-0.01),(0.09,-0.01)], 0.078, S)]  # mag well
    body = join("SM_SMG_Body", o)
    mag = [prism([(0.095,0.02),(0.175,0.02),(0.19,-0.08),(0.23,-0.19),(0.15,-0.215),(0.11,-0.10)], 0.058, I),
           prism([(0.145,-0.218),(0.235,-0.19),(0.25,-0.22),(0.155,-0.252)], 0.072, B)]
    for s in (-1,1):
        for i in range(4):
            x, z = 0.118+i*0.012, -0.045-i*0.038
            mag.append(prism([(x,z),(x+0.05,z+0.008),(x+0.052,z-0.004),(x+0.004,z-0.012)], 0.004, G, y=s*0.030, bevel=0))
    mag = join("SM_SMG_Magazine", mag, (0.135,0,0.0))
    trig = trigger(m, "SM_SMG_Trigger")
    for p in (mag, trig): p.parent = body
    socket("Muzzle",(0.575,0,0.10),body); socket("ShellEject",(0.05,-0.06,0.15),body)

# ---------- Grenade launcher: "Maw" ----------
def launcher():
    m = reset(); I, S, B, F, G = (m[k] for k in ("iron","steel","bone","flesh","fire"))
    o = grip(m)
    o += [prism([(-0.17,0.0),(0.02,0.0),(0.02,0.215),(-0.11,0.215),(-0.17,0.16)], 0.125, I, bevel=0.016),
          prism([(-0.02,-0.01),(0.30,-0.01),(0.33,0.025),(-0.02,0.025)], 0.075, I),     # lower frame
          prism([(-0.03,0.215),(0.30,0.215),(0.27,0.255),(-0.01,0.255)], 0.075, I),     # top strap
          prism([(0.245,0.0),(0.31,0.0),(0.33,0.23),(0.255,0.24)], 0.15, I, bevel=0.016),
          cyl((0.0,0,0.11),(0.27,0,0.11),0.022,S)]
    for i in range(6):   # vertebrae rail
        x = -0.02+i*0.052
        o += [prism([(x,0.245),(x+0.036,0.245),(x+0.026,0.278),(x+0.008,0.278)], 0.048, B),
              spike((x+0.018,0,0.27),(x-0.02,0,0.325),0.013,B)]
    # barrel
    C = 0.165
    o += [cyl((0.30,0,C),(0.56,0,C),0.072,I), cyl((0.30,0,0.055),(0.54,0,0.055),0.034,S)]
    for x in (0.34,0.41,0.48):
        o += [cyl((x,0,C),(x+0.022,0,C),0.092,S), cyl((x+0.038,0,C),(x+0.048,0,C),0.0735,G,bevel=0)]
    # sculpted demon head muzzle
    up = [prism([(0.53,0.19),(0.68,0.215),(0.72,0.25),(0.66,0.278),(0.60,0.29),(0.53,0.265)], 0.175, B, bevel=0.03),
          cyl((0.695,0,0.248),(0.74,0,0.228),0.035,B)]
    for q in (-1,1):
        up.append(tube([(0.71,q*0.03,0.265),(0.65,q*0.085,0.291),(0.55,q*0.095,0.285)],0.018,0.034,B))
        up.append(tube([(0.68,q*0.075,0.222),(0.61,q*0.095,0.228),(0.54,q*0.085,0.205)],0.016,0.030,B))
    low = [prism([(0.53,0.13),(0.66,0.078),(0.70,0.045),(0.60,0.028),(0.53,0.062)], 0.15, B, bevel=0.028)]
    low += [tube([(0.695,q*0.02,0.055),(0.62,q*0.075,0.06),(0.535,q*0.082,0.11)],0.018,0.030,B) for q in (-1,1)]
    o += [sculpt(up, B, 0.006, 0.010, 3600), sculpt(low, B, 0.006, 0.009, 2200),
          cyl((0.54,0,C),(0.625,0,C),0.068,I), cyl((0.622,0,C),(0.628,0,C),0.048,G,bevel=0)]
    br = m["bronze"]
    o += trim([(-0.17,0.0),(0.02,0.0),(0.02,0.215),(-0.11,0.215),(-0.17,0.16)], 0.0615, br, 0.006)
    o += rivets([(0.268,0.025),(0.30,0.025),(0.275,0.215),(0.31,0.21),(0.29,0.12)], 0.074, br, 0.010)
    o += rivets([(-0.148,0.025),(-0.005,0.025),(-0.005,0.19),(-0.148,0.145)], 0.0625, br, 0.009)
    for x in (0.302,0.535):
        o.append(cyl((x,0,C),(x+0.018,0,C),0.096,br,seg=32))
    o += teeth(0.565,0.675,0.205,0.078,4,-0.055,B,z1=0.221) + teeth(0.565,0.655,0.11,0.068,4,0.045,B,z1=0.073)
    for s in (-1,1):
        o += [prism([(0.595,0.247),(0.66,0.252),(0.65,0.272),(0.60,0.268)], 0.008, G, y=s*0.096, bevel=0),
              tube([(0.60,s*0.07,0.285),(0.50,s*0.14,0.33),(0.38,s*0.165,0.27),(0.40,s*0.15,0.17),(0.50,s*0.145,0.17)],0.040,0.003,B,ridges=0.07,samples=40),
              tube([(0.30,s*0.055,0.05),(0.16,s*0.09,0.015),(0.02,s*0.085,0.02),(-0.10,s*0.066,0.09)],0.019,0.015,F,ridges=0.12),
              prism([(-0.14,0.055),(-0.025,0.055),(0.0,0.10),(-0.03,0.175),(-0.13,0.165)], 0.014, S, y=s*0.066)]
    # foregrip and stock
    o += [tube([(0.43,0,0.03),(0.41,0,-0.06),(0.38,0,-0.14)],0.035,0.030,F,ridges=0.09),
          spike((0.38,0,-0.135),(0.35,0,-0.205),0.030,B),
          tube([(-0.15,0,0.17),(-0.26,0,0.165),(-0.38,0,0.13)],0.036,0.030,B,ridges=0.10),
          tube([(-0.15,0,0.04),(-0.27,0,0.005),(-0.38,0,-0.005)],0.024,0.022,I),
          prism([(-0.43,0.185),(-0.36,0.165),(-0.35,-0.01),(-0.40,-0.07),(-0.445,0.0)], 0.095, I, bevel=0.016)]
    for s in (-1,1):
        o.append(spike((-0.425,s*0.025,0.17),(-0.47,s*0.04,0.245),0.022,B))
    o += runes(-0.125, 0.12, 0.075, 4, 0.032, G)
    body = join("SM_Launcher_Body", o)
    # six-shot drum, axis along X
    cz = 0.11; d = [cyl((0.035,0,cz),(0.235,0,cz),0.105,I,seg=36,bevel=0.01),
                    cyl((0.045,0,cz),(0.065,0,cz),0.114,S,seg=36), cyl((0.205,0,cz),(0.225,0,cz),0.114,S,seg=36)]
    for k in range(6):
        t = k/6*math.tau+math.pi/6; y, z = math.cos(t), math.sin(t)
        d += [cyl((0.02,y*0.07,cz+z*0.07),(0.25,y*0.07,cz+z*0.07),0.033,S,seg=16),
              cyl((0.016,y*0.07,cz+z*0.07),(0.254,y*0.07,cz+z*0.07),0.017,G,seg=12,bevel=0)]
        u = t+math.pi/6; y, z = math.cos(u), math.sin(u)
        d.append(tube([(0.07,y*0.104,cz+z*0.104),(0.135,y*0.112,cz+z*0.112),(0.20,y*0.104,cz+z*0.104)],0.007,0.007,F,seg=8,ridges=0.2))
    for x in (0.055,0.215):
        d.append(cyl((x-0.004,0,cz),(x+0.004,0,cz),0.118,m["bronze"],seg=36))
    drum = join("SM_Launcher_Drum", d, (0.135,0,cz))
    trig = trigger(m, "SM_Launcher_Trigger")
    for p in (drum, trig): p.parent = body
    socket("Muzzle",(0.74,0,C),body)

# ---------- export and preview ----------
def render(name):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.samples = 32; sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 1400, 850
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.16,0.14,0.13,1)
    def look(o, t): o.rotation_euler = (V(t)-o.location).to_track_quat("-Z","Y").to_euler()
    pts = [o.matrix_world @ V(c) for o in sc.objects if o.type == "MESH" for c in o.bound_box]
    mid = V([(min(p[i] for p in pts)+max(p[i] for p in pts))/2 for i in range(3)])
    size = max(p.x for p in pts)-min(p.x for p in pts)
    for loc, e, col in (((1,-1.5,1.4),45,(1,0.92,0.82)), ((-1.3,-0.8,0.3),18,(0.55,0.7,1)), ((0.2,1.2,1),40,(1,0.35,0.15)), ((0,-0.3,2),15,(1,1,1))):
        l = bpy.data.lights.new("l","AREA"); l.energy = e*1.7; l.color = col; l.size = 0.8
        o = bpy.data.objects.new("Preview_Light", l); sc.collection.objects.link(o); o.location = V(loc); look(o, mid)
    cam = bpy.data.cameras.new("cam"); c = bpy.data.objects.new("Preview_Camera", cam)
    sc.collection.objects.link(c); sc.camera = c; cam.lens = 70
    for view, d in (("side",(0,-1,0.02)), ("hero",(0.75,-1,0.42))):
        c.location = mid + V(d).normalized()*size*2.25; look(c, mid)
        sc.render.filepath = f"{ROOT}/renders/{name}_{view}.png"; bpy.ops.render.render(write_still=True)

for name, fn in (("SMG", smg), ("GrenadeLauncher", launcher)):
    fn(); bpy.context.view_layer.update()
    tris = sum(len(p.vertices)-2 for o in bpy.data.objects if o.type == "MESH" for p in o.data.polygons)
    print("TRIS", name, tris)
    bpy.ops.export_scene.fbx(filepath=f"{ROOT}/export/SM_{name}.fbx", object_types={"MESH","EMPTY"},
        mesh_smooth_type="FACE", use_tspace=False, path_mode="COPY", embed_textures=True,
        apply_scale_options="FBX_SCALE_NONE", axis_forward="-Y", axis_up="Z")
    render(name)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=f"{ROOT}/blend/{name}.blend", compress=True)
