"""Nuage de la reponse par coquille — etape f du lot L6."""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '../../src')
from doe import charger, COQUILLES

train, test, meta = charger('../../data')
C = {'S0': '#1D6684', 'S1': '#3A9AB2', 'S2': '#D99A2B', 'S3': '#B4541F'}

fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.2))

a = ax[0]
a.scatter(train['u1'] * 2.5 + 2.5, train['f1'], s=6, c='.75', alpha=.55,
          label=f"apprentissage ({len(train['f1'])} pts)", zorder=1, lw=0)
for nom in COQUILLES:
    m = test['coquille'] == nom
    a.scatter(test['u1'][m] * 2.5 + 2.5, test['f1'][m], s=13, c=C[nom], alpha=.85,
              label=f'{nom} ({m.sum()} pts)', zorder=2, lw=0)
a.set_xlabel(r'$\log_{10} k_\theta$   (N$\cdot$m$\cdot$rad$^{-1}$)')
a.set_ylabel(r'$f_1$ (Hz)')
a.set_title('(a) la réponse, par coquille', fontsize=10)
a.legend(fontsize=7.5, frameon=False, ncol=2, loc='upper left')
a.grid(alpha=.22)

b = ax[1]
d_all = np.concatenate([train['d_retenu'], test['d_retenu']])
b.hist(train['d_retenu'], bins=np.linspace(0, 2, 61), color='.75', label='apprentissage')
for nom in COQUILLES:
    m = test['coquille'] == nom
    b.hist(test['d_retenu'][m], bins=np.linspace(0, 2, 61), color=C[nom], alpha=.9, label=nom)
for x in (1.0, 1.25, 1.5):
    b.axvline(x, color='.35', lw=1, ls='--')
b.set_xlabel(r'$d(\mathbf{u}) = \|\mathbf{u}\|_\infty$')
b.set_ylabel('nombre de points')
b.set_title(r'(b) la variable contrôlée — mode « ' + meta['mode'] + ' »', fontsize=10)
b.legend(fontsize=7.5, frameon=False, ncol=2)
b.grid(alpha=.22)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(f'plan_experience.{ext}', dpi=200, bbox_inches='tight')

print(f"mode : {meta['mode']}")
print(f"{'coquille':<6} {'n':>4} {'d min':>8} {'d max':>8} {'d moyen':>9} {'f1 min':>8} {'f1 max':>8}")
for nom in COQUILLES:
    m = test['coquille'] == nom
    d = test['d_retenu'][m]; f = test['f1'][m]
    print(f"{nom:<6} {m.sum():>4} {d.min():>8.4f} {d.max():>8.4f} {d.mean():>9.4f}"
          f" {f.min():>8.3f} {f.max():>8.3f}")
print(f"\napprentissage : {len(train['f1'])} pts, f1 de {train['f1'].min():.3f} a {train['f1'].max():.3f} Hz")
