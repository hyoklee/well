# Concept: VRMSE and the paper's Table 2 claims

**VRMSE** (App. E.3): sqrt(⟨|u−v|²⟩ / (⟨|u−ū|²⟩ + 1e−7)).
- ⟨·⟩ is the spatial mean of one channel of one sample.
- Vector and tensor components are separate channels.
- The score averages over samples, then channels.
- Predicting the spatial mean scores 1.

[../src/ref/well_verify.py](../src/ref/well_verify.py) implements it this way.

**Near-constant fields.** active_matter's concentration has std 0.003 around
mean 1.0. A field with such small spatial variance makes VRMSE sensitive to
tiny absolute errors.

**Table 2 vs its own text (T-1).** §4 says "CNextU-net … outperforms the
others on 8 of the 17 experiments" and "9/17 favor U-net type models while 8
favor spectral models". In the printed v3 Table 2, the row minimum is:
- CNextU-net **10**: acoustic, active_matter, euler, MHD_64, planetswe,
  rayleigh_benard, rayleigh_taylor, TGC, TRL2D, TRL3D;
- U-net 1: supernova_64;
- FNO 4: convective_envelope_rsg, gray_scott, helmholtz, shear_flow;
- TFNO 2: post_neutron_star_merger, viscoelastic.

That gives **11 U-net type against 6 spectral**. The rayleigh_benard FNO
cell is printed "0..3553".
