"""Test de mutation : on casse le simulateur exprès, et on verifie que la suite rougit.
Un test qui ne tombe sur aucune de ces erreurs ne protege de rien."""
import re, shutil, subprocess, sys, tempfile, pathlib, json

SRC = pathlib.Path('/home/claude/L4/repo/metamodele-uq-poutre')
MUTATIONS = [
 ("signe dans Ke",            "[12.0,          6.0 * le,      -12.0,          6.0 * le],",
                              "[12.0,          6.0 * le,       12.0,          6.0 * le],"),
 ("chiffre dans Me (54->45)", "[156.0,        22.0 * le,      54.0,        -13.0 * le],",
                              "[156.0,        22.0 * le,      45.0,        -13.0 * le],"),
 ("k_theta sur w_0",          "K[1, 1] += k_theta", "K[0, 0] += k_theta"),
 ("m_p sur la rotation",      "M[2 * n_e, 2 * n_e] += m_p", "M[2 * n_e + 1, 2 * n_e + 1] += m_p"),
 ("theta_0 elimine aussi",    "free = np.arange(1, K.shape[0])", "free = np.arange(2, K.shape[0])"),
 ("facteur 420 -> 42",        "(rhoA * le / 420.0)", "(rhoA * le / 42.0)"),
 ("2*pi oublie",              "f = np.sqrt(omega2) / (2.0 * np.pi)", "f = np.sqrt(omega2)"),
 ("table de connectivite",    "d = np.arange(2 * e, 2 * e + 4)", "d = np.arange(e, e + 4)"),
 ("inertie b t^3 / 6",        "return b * t, b * t ** 3 / 12.0", "return b * t, b * t ** 3 / 6.0"),
 ("aire b*t -> b*t/2",        "return b * t, b * t ** 3 / 12.0", "return b * t / 2, b * t ** 3 / 12.0"),
 ("clip du zero numerique",   "omega2 = np.clip(eigh(Kc, Mc, eigvals_only=True), 0.0, None)",
                              "omega2 = eigh(Kc, Mc, eigvals_only=True)"),
 ("constante beta_1 L",       "BETA_L_CANTILEVER = 1.8751040687119612", "BETA_L_CANTILEVER = 1.8851040687119612"),
 ("rho 2780 -> 2700",         "RHO_DEFAULT = 2780.0", "RHO_DEFAULT = 2700.0"),
]
base = (SRC / 'src' / 'beam_fem.py').read_text()
lignes = []
for nom, old, new in MUTATIONS:
    assert base.count(old) == 1, (nom, base.count(old))
    with tempfile.TemporaryDirectory() as d:
        w = pathlib.Path(d) / 'repo'
        shutil.copytree(SRC, w)
        (w / 'src' / 'beam_fem.py').write_text(base.replace(old, new))
        r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--no-header', '-x', '--tb=no'],
                           cwd=w, capture_output=True, text=True, timeout=300)
        out = r.stdout
        m = re.search(r'(\d+) failed', out)
        nf = int(m.group(1)) if m else 0
        err = 'AssertionError' in out or 'error' in out.lower()
        premier = re.findall(r'(tests/test_fem\.py::\S+)', out)
        lignes.append(dict(mutation=nom, rouge=(r.returncode != 0),
                           premier_echec=premier[0].split('::', 1)[1] if premier else '—',
                           code=r.returncode))
print(f"{'mutation':<28} {'suite':<8} premier test qui tombe")
print('-' * 92)
for l in lignes:
    print(f"{l['mutation']:<28} {'ROUGE' if l['rouge'] else '** VERT **':<8} {l['premier_echec']}")
survivants = [l['mutation'] for l in lignes if not l['rouge']]
print('-' * 92)
print(f"{len(lignes) - len(survivants)} / {len(lignes)} mutations detectees."
      + (f"  SURVIVANTES : {survivants}" if survivants else "  Aucune mutation ne survit."))
json.dump(lignes, open('/home/claude/L4/calc/mutations.json', 'w'), indent=1)
