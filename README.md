# Hellforge Weapons

Original demonic weapons for a Doom-style shooter built in Unreal Engine.

| Weapon | Triangles | Moving parts |
|---|---|---|
| SMG | ~20k | Magazine, trigger |
| Grenade launcher | ~28k | Six-shot drum, trigger |

![SMG](renders/SMG_hero.png)
![Grenade launcher](renders/GrenadeLauncher_hero.png)

## Contents
- `blend/`: Blender 5.0 source files, textures packed
- `export/`: FBX for Unreal
- `textures/`: 1024 px tiling BaseColor, Roughness and Normal maps
- `scripts/build.py`: regenerates everything (`pip install bpy`, Python 3.11)

## Unreal import
1. Import the FBX as a Static Mesh with **Combine Meshes off** so the moving parts stay separate. Or import with it on for a single pickup mesh.
2. Forward is +X, up is +Z, and the origin is at the pistol grip. Check the scale on import (SMG is about 95 cm long).
3. Normal maps are OpenGL style: enable **Flip Green Channel** on each `_Normal` texture.
4. Check that Roughness textures have sRGB off and are connected. Set Metallic to 1 on `BlackIron` and `WornSteel` and `Bronze`.
5. For `Hellfire`, use an emissive colour of about (1, 0.09, 0) with a strength you like, plus bloom.
6. `SOCKET_Muzzle` (and `SOCKET_ShellEject` on the SMG) mark effect spawn points.

## Not included
No rig, animations, LODs or baked per-weapon texture atlas. UVs are box-projected for tiling textures and overlap, so lightmaps need Unreal's generated UV channel.
