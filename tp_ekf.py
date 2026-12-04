#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP individuel EKF : 18 fonctions à écrire, six parties

Lancer : python3 tp_ekf.py --partie 1
Carte seule : --carte. Export sans fenêtres : --sans-affichage.
Les contrats des fonctions et les tâches figurent dans le sujet PDF.
"""
import argparse
from pathlib import Path
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Circle

DT = 0.1
T_MAX = 100.0
N_MAX = int(round(T_MAX / DT))
BEACONS = np.array([[-4., -3.], [22., -3.], [8., 23.]])
GOALS = np.array([[12., 2.], [12., 10.], [3., 11.]])
X0 = np.array([2., 2., 0., 0.])
STD0 = np.array([0.4, 0.4, 0.08, np.deg2rad(10.)])
P0 = np.diag(STD0**2)
Q_DENSITY = np.array([0.015, 0.015, 0.06, 0.025])**2
Q = DT * np.diag(Q_DENSITY)
SIGMA_V = 0.08
SIGMA_R = 0.25
V_MAX, A_MAX, OMEGA_MAX = 0.9, 0.35, 0.7
WP_SWITCH, STOP_SWITCH, STOP_SPEED = 0.45, 0.20, 0.12
WP_TOL, FINAL_TOL = 0.9, 0.6
DROPOUT = (25., 32.)
COLORS = {'real':'#222222','ekf':'#1679B5','dr':'#D96924','fix':'#8B52A2','goal':'#25946A'}

# === TRAVAIL A REALISER ===

# ========================== Partie 1 ==========================

def f(x, u): # x = [px, py, [v], [theta]], u = [a, omega]
    px, py, v, theta = x.flatten()
    a, omega = u.flatten()
    px_next = px + DT*v*np.cos(theta)
    py_next = py + DT*v*np.sin(theta)
    v_next = v + DT*a
    theta_next = theta + DT*omega
    return np.array([px_next, py_next, v_next, theta_next])


def generer_bruits(graine=7, ideal=False):
    if ideal:
        bruits = {"initial": np.zeros(4), "alpha": np.zeros((N_MAX, 4)), "beta_v": np.zeros(N_MAX + 1), "beta_r": np.zeros((N_MAX + 1, 3))}
    else:
        np.random.seed(graine)
        bruits = {"initial": np.random.multivariate_normal(np.zeros(4), P0),
                "alpha": np.random.multivariate_normal(np.zeros(4), Q, N_MAX),
                "beta_v": np.random.normal(0., SIGMA_V, N_MAX + 1),
                "beta_r": np.random.normal(0., SIGMA_R, (N_MAX + 1, 3))}
        
    return bruits


def mesurer(x_reel, k, bruit, coupure=None): # Generate measurements
    t = k * DT
    v = x_reel[2] + bruit['beta_v'][k]
    if k%10 == 0 and (coupure is None or (t < coupure[0] or t >= coupure[1])):
        ids = np.arange(len(BEACONS))
        r = np.linalg.norm([x_reel[0], x_reel[1]] - BEACONS[ids], axis=1) + bruit['beta_r'][k, ids]
    else:
        ids = np.array([], dtype=int)
        r = np.array([])
    yk = np.concatenate(([v], r))
    return yk, ids

# ========================== Partie 2 ==========================

def estime(journal):
    u, y = journal['u'], journal['y']
    n = len(journal['t'])
    x = X0.copy()
    states = []
    for k in range(n):
        v = y[k][0]
        x[2] = v
        states.append(x.copy())
        x = f(x, u[k])

    return {'x': np.array(states), 'P': None}


def g(x, ids):
    if len(ids) == 0:
        r = np.array([x[2]])
    else:
        r = np.linalg.norm([x[0], x[1]] - BEACONS[ids], axis=1)
        r = np.concatenate(([x[2]], r))
    return r


def positions_balises(journal):
    y, ids = journal['y'], journal['ids']
    positions = []
    times = []
    t = journal['t']

    for k in range(len(t)):
        if len(ids[k]) == 3:
            ordre = np.argsort(ids[k])
            p = instant_position(np.asarray(y[k][1:])[ordre])
            positions.append(p)
            times.append(t[k])

    p_arr = np.array(positions) if positions else np.empty((0, 2))
    return {'p': p_arr, 't': np.array(times)}

# ========================== Partie 3 ==========================

def jac_f(x, u):
    A = np.array([[1, 0, DT*np.cos(x[3]), -DT*x[2]*np.sin(x[3])],
                [0, 1, DT*np.sin(x[3]), DT*x[2]*np.cos(x[3])],
                [0, 0, 1, 0],
                [0, 0, 0, 1]])
    
    return A


def jac_g(x, ids):
    if len(ids) == 0:
        C = np.array([[0, 0, 1, 0]])
    else:
        r = np.maximum(1e-6, g(x, ids)) # Guarantee no division by zero
        n_ids = len(ids)
        Dx0 = np.concatenate(([0], (x[0] - BEACONS[ids, 0]) / r[1:]))
        Dx1 = np.concatenate(([0], (x[1] - BEACONS[ids, 1]) / r[1:]))
        Dx2 = np.concatenate(([1], np.zeros(n_ids)))
        Dx3 = np.zeros(n_ids + 1)
        C = np.array([Dx0, Dx1, Dx2, Dx3]).T
        
    return C


def jac_numerique(fonction, x, epsilon=1e-6):
    x = np.asarray(x, dtype=float)
    jacobian = []
    for i in range(len(x)):
        x_plus = x.copy()
        x_plus[i] += epsilon
        f_plus = np.atleast_1d(fonction(x_plus))

        x_minus = x.copy()
        x_minus[i] -= epsilon
        f_minus = np.atleast_1d(fonction(x_minus))

        jacobian.append((f_plus - f_minus) / (2 * epsilon))

    return np.array(jacobian).T

# ========================== Partie 4 ==========================

def corriger(x_prior, P_prior, y, ids):
    C = jac_g(x_prior, ids)
    ỹ = y - g(x_prior, ids)

    # Incertitudes des mesures
    P_incert = np.diag(np.concatenate(([SIGMA_V**2], [SIGMA_R**2]*len(ids))))

    S = C@P_prior@C.T + P_incert
    K = np.linalg.solve(S, C @ P_prior).T

    I = np.eye(len(x_prior))
    x_post = x_prior + K @ ỹ
    P_post = (I - K @ C) @ P_prior @ (I - K @ C ).T + K @ P_incert @ K.T
    P_post = (P_post + P_post.T) / 2  # Ensure symmetry

    return np.array(x_post), np.array(P_post)


def predire(x_post, P_post, u):
    A = jac_f(x_post, u)
    x_predit = f(x_post, u)
    P_predit = A @ P_post @ A.T + Q

    return np.array(x_predit), np.array(P_predit)


def ekf(journal):
    n = len(journal['t'])
    y, u, ids = journal['y'], journal['u'], journal['ids']
    x = X0.copy()
    P = P0.copy()
    states = []
    covar = []
    for k in range(n):
        x, P = corriger(x, P, y[k], ids[k])
        states.append(x)
        covar.append(P)
        x, P = predire(x, P, u[k])

    return {'x': np.array(states), 'P': np.array(covar)}

# ========================== Partie 5 ==========================

def naviguer(mode, bruit, coupure=None):
    t = []; real = []; u = []; y = []; ids = []; target = []; crossings = []; done = False
    x = X0.copy()
    x_real = X0 + bruit['initial']
    if mode == 'ekf':
        P = P0.copy()
    else:
        P = None
    j = 0
    states = []
    covar = []
    for k in range(N_MAX + 1):
        yk, idsk = mesurer(x_real, k, bruit, coupure)
        t.append(k*DT)
        real.append(x_real.copy())
        y.append(yk.copy())
        ids.append(idsk.copy())

        if mode == 'ekf':
            x, P = corriger(x, P, yk, idsk)
            covar.append(P.copy())
        else:
            x[2] = yk[0]

        states.append(x.copy())

        uk, j_, donek = commande(x, j)
        u.append(uk.copy())
        target.append(j_)

        if j_ != j:
            crossings.append((j, k))
        j = j_

        if donek or k == N_MAX:
            done = bool(donek)
            break

        if mode == 'ekf':
            x, P = predire(x, P, uk)
        else:
            x = f(x, uk)

        x_real = f(x_real, uk) + bruit['alpha'][k]

    estimation = {'x': np.array(states), 'P': np.array(covar) if mode == 'ekf' else None}
    journal = {'t': np.array(t), 'real': np.array(real), 'u': np.array(u), 'y': y, 'ids': ids, 'target': np.array(target), 'done': done, 'crossings': crossings}
    
    return journal, estimation


def evaluer(journal, estimation=None, horizon=30.):
    i = int(round(horizon / DT)) + 1
    if len(journal['t']) < i:
        raise ValueError(f"Horizon {horizon} exceeds simulation time {journal['t'][-1]}")

    real = journal['real']
    if estimation is not None:
        x = estimation['x']
        rmse = np.linalg.norm(x[:i, :2] - real[:i, :2]) / np.sqrt(i)
        rmse_cap = np.linalg.norm(angle_diff(x[:i, 3], real[:i, 3])) / np.sqrt(i)
    else:
        rmse = np.nan
        rmse_cap = np.nan

    final_error = np.linalg.norm(real[-1, :2] - GOALS[-1])
    crossings = np.asarray(journal['crossings'], dtype=int).reshape(-1, 2)
    passages_ok = (len(crossings) == len(GOALS) - 1) and (
        np.linalg.norm(real[crossings[:, 1], :2] - GOALS[:-1], axis=1) <= WP_TOL
    ).all()

    return {
        'rmse': float(rmse),
        'rmse_cap': float(rmse_cap),
        'erreur_finale': float(final_error),
        'temps': float(journal['t'][-1]),
        'declare': bool(journal['done']),
        'passages': bool(passages_ok),
        'succes': bool(journal['done'] and passages_ok and (final_error <= FINAL_TOL))
    }


def comparer(journal, dr, filtre, fixes):
    real = journal['real'][:, :2]
    n_tous = len(real)
    tous = {
        'estime': float(np.linalg.norm(dr['x'][:, :2] - real) / np.sqrt(n_tous)),
        'ekf': float(np.linalg.norm(filtre['x'][:, :2] - real) / np.sqrt(n_tous)),
    }

    idx = [k for k, ids_k in enumerate(journal['ids']) if len(ids_k) == 3]
    real_bal = real[idx]
    n_bal = len(idx)
    balises = {
        'estime': float(np.linalg.norm(dr['x'][idx, :2] - real_bal) / np.sqrt(n_bal)),
        'ekf': float(np.linalg.norm(filtre['x'][idx, :2] - real_bal) / np.sqrt(n_bal)),
        'trilat': float(np.linalg.norm(fixes['p'] - real_bal) / np.sqrt(n_bal)),
    }
    return {'tous': tous, 'balises': balises}

# ========================== Partie 6 ==========================

def retirer_distances(journal, intervalle):
    copy_journal = deepcopy(journal)
    if intervalle is None:
        return copy_journal
    
    start, end = intervalle
    for k, t in enumerate(copy_journal['t']):
        if start <= t < end:
            copy_journal['ids'][k] = np.array([], dtype=int)
            copy_journal['y'][k] = np.array([copy_journal['y'][k][0]])

    return copy_journal


def experience_coupure(bruit, intervalle=DROPOUT):
    j_ref = reference(bruit)
    j_coup = retirer_distances(j_ref, intervalle)
    assert any(len(ids_k) == 3 for ids_k, tk in zip(j_ref['ids'], j_ref['t']) if intervalle[0] <= tk < intervalle[1])

    ekf_ref = ekf(j_ref)
    ekf_coup = ekf(j_coup)
    afficher(j_ref, dr=estime(j_ref), filtre=ekf_ref, fixes=positions_balises(j_ref))

    print("\n=== Rejeu sur même trajectoire ===")
    print(f"{'Mode':<14} | {'RMSE pos [m]':<13} | {'RMSE cap [rad]':<14} | {'Err. finale [m]':<15} | {'Déclarée':<9} | {'Passages':<9} | {'Succès':<7}")
    print("-" * 99)
    for lbl, ev in [("Sans coupure", evaluer(j_ref, ekf_ref)), ("Avec coupure", evaluer(j_coup, ekf_coup))]:
        print(f"{lbl:<14} | {ev['rmse']:<13.4f} | {ev['rmse_cap']:<14.4f} | {ev['erreur_finale']:<15.4f} | {str(ev['declare']):<9} | {str(ev['passages']):<9} | {str(ev['succes']):<7}")

    instants = [intervalle[0] - DT, intervalle[1] - DT, intervalle[1]]
    print(f"\n=== Relevés en rejeu (coupure {intervalle}) ===")
    print(f"{'Instant t [s]':<14} | {'Erreur pos [m]':<16} | {'sqrt(trace(Gamma_p)) [m]':<25}")
    print("-" * 61)
    for t_cible in instants:
        k = int(round(t_cible / DT))
        if k < len(j_coup['t']):
            err_pos = np.linalg.norm(ekf_coup['x'][k, :2] - j_coup['real'][k, :2])
            incert_p = np.sqrt(np.trace(ekf_coup['P'][k, :2, :2]))
            print(f"{t_cible:<14.1f} | {err_pos:<16.4f} | {incert_p:<25.4f}")

    afficher(j_coup, dr=estime(j_coup), filtre=ekf_coup,
             fixes=positions_balises(j_coup), coupure=intervalle)

    # 2. Navigation EKF en boucle fermée (avec et sans coupure)
    nav_sans, ekf_nav_sans = naviguer('ekf', bruit, coupure=None)
    nav_avec, ekf_nav_avec = naviguer('ekf', bruit, coupure=intervalle)

    print("\n=== Navigation EKF (boucle fermée) ===")
    print(f"{'Mode':<14} | {'RMSE pos [m]':<13} | {'RMSE cap [rad]':<14} | {'Err. finale [m]':<15} | {'Déclarée':<9} | {'Passages':<9} | {'Succès':<7}")
    print("-" * 99)
    for lbl, ev in [("Sans coupure", evaluer(nav_sans, ekf_nav_sans)), ("Avec coupure", evaluer(nav_avec, ekf_nav_avec))]:
        print(f"{lbl:<14} | {ev['rmse']:<13.4f} | {ev['rmse_cap']:<14.4f} | {ev['erreur_finale']:<15.4f} | {str(ev['declare']):<9} | {str(ev['passages']):<9} | {str(ev['succes']):<7}")

    print(f"\n=== Relevés en navigation fermée (coupure {intervalle}) ===")
    print(f"{'Instant t [s]':<14} | {'Erreur pos [m]':<16} | {'sqrt(trace(Gamma_p)) [m]':<25}")
    print("-" * 61)
    for t_cible in instants:
        k = int(round(t_cible / DT))
        if k < len(nav_avec['t']):
            err_pos = np.linalg.norm(ekf_nav_avec['x'][k, :2] - nav_avec['real'][k, :2])
            incert_p = np.sqrt(np.trace(ekf_nav_avec['P'][k, :2, :2]))
            print(f"{t_cible:<14.1f} | {err_pos:<16.4f} | {incert_p:<25.4f}")
    print()
    afficher(nav_sans, filtre=ekf_nav_sans, fixes=positions_balises(nav_sans))
    afficher(nav_avec, filtre=ekf_nav_avec, fixes=positions_balises(nav_avec), coupure=intervalle)


def campagne(graines, intervalles):
    results = []
    for i in graines:
        bruit = generer_bruits(i)
        for interval in intervalles:
            j, e = naviguer('ekf', bruit, interval)
            r = evaluer(j, e)
            results.append({'graine': i, 'intervalle': interval, **r})

    return results


# === SUPPORT FOURNI : COMMANDE, REFERENCE, TRILATERATION, FIGURES ===

def angle_diff(a, b):
    return (np.asarray(a) - np.asarray(b) + np.pi) % (2*np.pi) - np.pi

def commande(x_est, j):
    # Aucun accès à la vérité. j est la cible courante.
    d = np.linalg.norm(GOALS[j] - x_est[:2])
    if j < len(GOALS)-1 and d <= WP_SWITCH:
        j += 1
        d = np.linalg.norm(GOALS[j] - x_est[:2])
    done = (j == len(GOALS)-1 and d <= STOP_SWITCH and abs(x_est[2]) <= STOP_SPEED)
    desired_heading = np.arctan2(*(GOALS[j] - x_est[:2])[::-1])
    e = float(angle_diff(desired_heading, x_est[3]))
    # Ralentissement dans les virages et à l'arrivée ; rotation sur place possible.
    speed = V_MAX * max(0., np.cos(e))**2
    if j == len(GOALS)-1:
        speed = min(speed, 0.8 * d)
    if done:
        speed = 0.
    a = np.clip(1.5 * (speed - x_est[2]), -A_MAX, A_MAX)
    omega = np.clip(1.8 * e, -OMEGA_MAX, OMEGA_MAX)
    return np.array([a, omega]), j, done

def instant_position(r):
    # Trilateration algébrique fournie : différences des distances AU CARRÉ.
    # Ce calcul auxiliaire ne change pas le modèle de bruit des distances de l'EKF.
    B = 2 * (BEACONS[1:] - BEACONS[0])
    d = r[0]**2 - r[1:]**2 + np.sum(BEACONS[1:]**2,axis=1) - np.sum(BEACONS[0]**2)
    return np.linalg.lstsq(B, d, rcond=None)[0]

def robot_patch(ax, x, color, scale=0.65):
    # Corps rectangulaire, roues latérales et repère avant.
    c, s = np.cos(x[3]), np.sin(x[3])
    rot = np.array([[c,-s],[s,c]])
    def poly(points, fill):
        pts = np.array(points) * scale @ rot.T + x[:2]
        ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=color, lw=1., zorder=6))
    poly([[-.55,-.32],[.55,-.32],[.55,.32],[-.55,.32]], 'white')
    for side in [-1,1]:
        yy = side * .42
        poly([[-.32,yy-.08],[.32,yy-.08],[.32,yy+.08],[-.32,yy+.08]],color)
    front = x[:2] + scale*.72*np.array([c,s])
    ax.plot([x[0],front[0]],[x[1],front[1]],color=color,lw=2,zorder=7)
    ax.scatter(*front,color=color,s=10,zorder=7)

def ellipse_position(ax, mean, P, color=COLORS['ekf']):
    values, vectors = np.linalg.eigh((P[:2,:2]+P[:2,:2].T)/2)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:,order]
    angle = np.rad2deg(np.arctan2(vectors[1,0],vectors[0,0]))
    # Quantile chi2(2, .95) = 5.991464547. Covariance MARGINALE de position.
    width, height = 2*np.sqrt(5.991464547*np.maximum(values,0.))
    ax.add_patch(Ellipse(mean[:2],width,height,angle=angle,fill=False,edgecolor=color,lw=1.5,alpha=.7))

def reference(bruit):
    """Générateur de données avec état parfait : référence explicitement idéale."""
    x = X0 + bruit['initial']
    j = 0
    journal = {c: [] for c in ['t', 'real', 'u', 'y', 'ids', 'target']}
    passages = []
    for k in range(N_MAX + 1):
        y, ids = mesurer(x, k, bruit)
        u, suivant, fin = commande(x, j)
        if suivant != j:
            passages.append((j, k))
        j = suivant
        valeurs = [k*DT, x.copy(), u.copy(), y.copy(), ids.copy(), j]
        for cle, valeur in zip(journal, valeurs):
            journal[cle].append(valeur)
        if fin or k == N_MAX:
            break
        x = f(x, u) + bruit['alpha'][k]
    for cle in ['t', 'real', 'u', 'target']:
        journal[cle] = np.asarray(journal[cle])
    journal.update(done=bool(fin), crossings=passages)
    return journal


def afficher(journal, dr=None, filtre=None, fixes=None, coupure=None):
    t, reel = journal['t'], journal['real']
    fig, ax = plt.subplots(figsize=(7, 7), layout='constrained')
    ax.scatter(*BEACONS.T, marker='^', c=COLORS['fix'], label='Balises')
    ax.scatter(*GOALS.T, marker='x', c=COLORS['goal'], label='Objectifs')
    for k, p in enumerate(GOALS):
        ax.add_patch(Circle(p, WP_TOL if k < 2 else FINAL_TOL, fill=False,
                            ec=COLORS['goal'], ls=':'))
    ax.plot(*reel[:, :2].T, c=COLORS['real'], label='Réelle')
    for data, nom, couleur in [(dr, 'Estime', COLORS['dr']), (filtre, 'EKF', COLORS['ekf'])]:
        if data is not None:
            ax.plot(*data['x'][:, :2].T, c=couleur, label=nom)
    if fixes is not None and len(fixes['t']):
        ax.scatter(*fixes['p'].T, s=10, color=COLORS['fix'], label='Trilatération')
    if filtre is not None:
        for k in range(0, len(t), 100):
            ellipse_position(ax, filtre['x'][k], filtre['P'][k])
    robot_patch(ax, reel[-1], COLORS['real'])
    ax.set(xlabel='x [m]', ylabel='y [m]', aspect='equal')
    ax.grid(alpha=.2); ax.legend()
    if dr is not None or filtre is not None:
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout='constrained')
        for data, nom, couleur in [(dr, 'Estime', COLORS['dr']), (filtre, 'EKF', COLORS['ekf'])]:
            if data is not None:
                axes[0].plot(t, np.linalg.norm(data['x'][:, :2]-reel[:, :2], axis=1), color=couleur, label=nom)
                axes[1].plot(t, np.rad2deg(angle_diff(data['x'][:, 3], reel[:, 3])), color=couleur, label=nom)
        if filtre is not None:
            P = filtre['P']
            axes[2].plot(t, np.sqrt(P[:, 0, 0]), label='sigma px', color=COLORS['ekf'])
            axes[2].plot(t, np.sqrt(P[:, 1, 1]), label='sigma py', color=COLORS['goal'])
        for ax in axes:
            if coupure:
                ax.axvspan(*coupure, color='#D9B45B', alpha=.3)
                ax.axvline(coupure[1], color=COLORS['fix'], ls='--')
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]: ax.legend()
        axes[0].set_ylabel('Erreur position [m]'); axes[1].set_ylabel('Erreur cap [deg]')
        axes[2].set(ylabel='Incertitude position [m]', xlabel='Temps [s]')


def main():
    x, u = np.array([5., 4., .7, .4]), np.array([.1, .2])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partie', type=int, choices=range(1, 7), default=1)
    parser.add_argument('--carte', action='store_true')
    parser.add_argument('--graine', type=int, default=7)
    parser.add_argument('--sans-affichage', action='store_true')
    parser.add_argument('--sortie', type=Path, default=Path('resultats'))
    args = parser.parse_args()
    if args.sans_affichage: plt.switch_backend('Agg')
    if args.carte:
        afficher({'t': np.array([0.]), 'real': X0[None, :]})
    else:
        try:
            if args.partie == 1:
                print("=== Vérification de l'intégration d'Euler sur 1 s (10 pas) ===")
                print(f"{'Cas testé':<28} | {'x_0':<18} | {'u = [a, omega]':<16} | {'x(1.0 s) obtenu':<28}")
                print("-" * 98)
                cas_f = [
                    ("Translation rectiligne", np.array([0., 0., 1., 0.]), np.array([0., 0.])),
                    ("Rotation pure",          np.array([0., 0., 0., 0.]), np.array([0., np.pi/2])),
                    ("Accélération linéaire",  np.array([0., 0., 0., 0.]), np.array([0.3, 0.])),
                    ("Translation + rotation", np.array([0., 0., 1., 0.]), np.array([0., np.pi/2])),
                ]
                def f_exacte(x0, u0, n=200000):  # solution exacte du modèle continu (a, omega constants)
                    s_, h_ = np.linspace(0., 1., n + 1), 1. / n
                    v_, th_ = x0[2] + u0[0] * s_, x0[3] + u0[1] * s_
                    return x0[:2] + np.array([np.sum(w[1:] + w[:-1]) * h_ / 2 for w in (v_ * np.cos(th_), v_ * np.sin(th_))])

                ecarts = []
                for nom_c, x_c, u_c in cas_f:
                    xk = x_c.copy()
                    for _ in range(10):
                        xk = f(xk, u_c)
                    ecarts.append((nom_c, float(np.linalg.norm(xk[:2] - f_exacte(x_c, u_c)))))
                    print(f"{nom_c:<28} | {np.array2string(x_c, precision=2):<18} | {np.array2string(u_c, precision=2):<16} | {np.array2string(xk, precision=4):<28}")
                print("Écart de position à la solution exacte du modèle continu (erreur d'Euler, O(dt)) :")
                for nom_c, ecart in ecarts:
                    print(f"  {nom_c:<26} : {ecart:.4f} m")
                assert all(ecart < 0.1 for _, ecart in ecarts) and ecarts[0][1] < 1e-12 and ecarts[1][1] < 1e-12

                b = generer_bruits(args.graine, ideal=False)
                b_bis = generer_bruits(args.graine, ideal=False)
                rep = all(np.array_equal(b[k], b_bis[k]) for k in b)
                print(f"\nReproductibilité : {rep} (attendu : True)")
                print(f"Écart-type empirique beta_v : {np.std(b['beta_v']):.4f} m/s (théorique : {SIGMA_V} m/s)")
                print(f"Écart-type empirique beta_r : {np.std(b['beta_r']):.4f} m   (théorique : {SIGMA_R} m)")
                print(f"Écart-type empirique alpha  : {np.round(np.std(b['alpha'], axis=0), 4)} (théorique : {np.round(np.sqrt(np.diag(Q)), 4)})")
                b_id = generer_bruits(args.graine, ideal=True)
                ok_id = all(not np.any(b_id[k]) for k in b_id)
                print(f"Mode idéal : tous les tableaux nuls : {ok_id} (attendu : True)")
                assert rep and ok_id

                print("\n[Tableau Partie 1 — Acquisitions de mesurer(x_reel, k, bruit, coupure)]")
                print(f"{'t [s]':>6} | {'Configuration':<16} | {'Vitesse':<7} | {'Nb dist.':<8} | {'ids':<10} | {'dim(y_k)':<8}")
                print("-" * 68)
                for tv in [0.0, 0.1, 1.0, 25.0, 31.0, 32.0]:
                    kv = int(round(tv / DT))
                    for lbl, cp in [("Sans coupure", None), ("Coupure [25,32[", DROPOUT)]:
                        yk, idsk = mesurer(X0, kv, b, coupure=cp)
                        if cp is not None and DROPOUT[0] <= tv < DROPOUT[1]:
                            assert len(idsk) == 0 and len(yk) == 1
                        elif kv % 10 == 0:
                            assert len(idsk) == 3 and len(yk) == 4
                        else:
                            assert len(idsk) == 0 and len(yk) == 1
                        vit = "Oui" if len(yk) - len(idsk) == 1 else "Non"
                        print(f"{tv:6.1f} | {lbl:<16} | {vit:<7} | {len(idsk):<8} | {str(list(map(int, idsk))):<10} | {len(yk):<8}")

                for kk in range(N_MAX + 1):
                    for cp in [None, DROPOUT]:
                        yk, idsk = mesurer(X0, kk, b, coupure=cp)
                        attendu = (kk % 10 == 0) and not (cp is not None and cp[0] <= kk * DT < cp[1])
                        assert len(yk) == 1 + len(idsk) and list(idsk) == ([0, 1, 2] if attendu else [])
                print("Assertions fréquences (10 Hz / 1 Hz) et bornes de la coupure [25,32[ sur toutes les dates : OK")

                j = reference(generer_bruits(args.graine, ideal=True))
                assert j['done'] and len(j['crossings']) == 2
                d_wp = [np.linalg.norm(j['real'][k_c, :2] - GOALS[idx_w]) for idx_w, k_c in j['crossings']]
                d_fin = np.linalg.norm(j['real'][-1, :2] - GOALS[-1])
                assert d_fin <= FINAL_TOL
                print("\n=== Validation de la simulation idéale ===")
                print(f"Arrivée déclarée : {j['done']} (t = {j['t'][-1]:.1f} s) | Nb passages : {len(j['crossings'])}/2")
                print(f"Distances aux waypoints : WP1 = {d_wp[0]:.4f} m, WP2 = {d_wp[1]:.4f} m (seuil <= {WP_TOL} m)")
                print(f"Distance finale à F     : {d_fin:.4f} m (seuil <= {FINAL_TOL} m)")
                afficher(j)

            elif args.partie == 2:
                print("\n[Prédiction des observations g(X0, ids)]")
                for ids_test in [[], [1], [2, 0], [2, 0, 1]]:
                    y_pred = g(X0, ids_test)
                    assert y_pred.shape == (1 + len(ids_test),)
                    print(f"ids = {str(ids_test):<10} -> dim = {len(y_pred)} | g(X0, ids) = {np.round(y_pred, 4)}")

                j = reference(generer_bruits(args.graine))
                fixes = positions_balises(j)
                print(f"\nNombre de localisations par trilatération (1 Hz) : {len(fixes['t'])}")

                # Analyse : direction déduite de deux positions trilatérées successives (Delta T = 1 s)
                p_fix, t_fix = fixes['p'], fixes['t']
                k_fix = np.round(t_fix / DT).astype(int)
                err_fix = np.linalg.norm(p_fix - j['real'][k_fix, :2], axis=1)
                paires = []
                for i_p in range(len(t_fix) - 1):
                    k0, k1 = k_fix[i_p], k_fix[i_p + 1]
                    th_k = j['real'][k0:k1 + 1, 3]
                    cap = np.arctan2(np.sin(th_k).mean(), np.cos(th_k).mean())
                    dp = p_fix[i_p + 1] - p_fix[i_p]
                    paires.append(dict(t=t_fix[i_p], i=i_p, dp_reel=np.linalg.norm(j['real'][k1, :2] - j['real'][k0, :2]),
                                       err_dir=float(np.rad2deg(angle_diff(np.arctan2(dp[1], dp[0]), cap)))))
                phases = [("Droite (2 <= t <= 11 s)", lambda ts: 2. <= ts <= 11.),
                          ("Arrivée (t >= 33 s)", lambda ts: ts >= 33.)]
                print("\n[Tableau — Direction déduite de 2 positions trilatérées successives (Delta T = 1 s), en deg]")
                print(f"{'Phase':<23} | {'Paires':<6} | {'|dp| réel [m]':<13} | {'sigma_p [m]':<11} | {'Err. dir. [deg]':<15} | {'atan(sigma_p/|dp|)':<18}")
                print("-" * 101)
                for nom_p, cond in phases:
                    sel = [q for q in paires if cond(q['t'])]
                    idx_pts = sorted({q['i'] for q in sel} | {q['i'] + 1 for q in sel})
                    sigma_p = float(np.sqrt(np.mean(err_fix[idx_pts] ** 2)))
                    dpr = float(np.mean([q['dp_reel'] for q in sel]))
                    rms_dir = float(np.sqrt(np.mean([q['err_dir'] ** 2 for q in sel])))
                    print(f"{nom_p:<23} | {len(sel):<6} | {dpr:<13.3f} | {sigma_p:<11.3f} | {rms_dir:<15.1f} | {np.rad2deg(np.arctan(sigma_p / dpr)):<18.1f}")
                afficher(j, dr=estime(j), fixes=fixes)

            elif args.partie == 3:
                x, u = np.array([5., 4., .7, .4]), np.array([.1, .2])
                assert np.allclose(jac_f(x, u), jac_numerique(lambda z: f(z, u), x), atol=1e-7)
                for ids in [[], [0], [0, 2], [0, 1, 2]]:
                    assert np.allclose(jac_g(x, ids), jac_numerique(lambda z: g(z, ids), x), atol=1e-7)
                print('Tests locaux des jacobiennes : OK')

                rng = np.random.default_rng(42)
                etats = []
                while len(etats) < 20:
                    cand = rng.uniform([-2., -2., 0.1, -np.pi], [20., 20., 1.0, np.pi])
                    if np.min(np.linalg.norm(cand[:2] - BEACONS, axis=1)) > 2.0:
                        etats.append(cand)

                print("\n=== Comparaison jacobiennes analytiques vs numériques (20 états) ===")
                print(f"Distance minimale aux balises sur ces 20 états : {min(np.min(np.linalg.norm(xk[:2] - BEACONS, axis=1)) for xk in etats):.2f} m")
                print(f"{'epsilon':<9} | {'max|dA|':<10} | {'ids=[]':<10} | {'ids=[0]':<10} | {'ids=[0,2]':<10} | {'ids=[0,1,2]':<10}")
                for eps in [1e-5, 1e-6]:
                    err_A = max(np.max(np.abs(jac_f(xk, u) - jac_numerique(lambda z: f(z, u), xk, eps))) for xk in etats)
                    errs_C = {
                        str(ids): max(np.max(np.abs(jac_g(xk, ids) - jac_numerique(lambda z: g(z, ids), xk, eps))) for xk in etats)
                        for ids in [[], [0], [0, 2], [0, 1, 2]]
                    }
                    assert err_A < 1e-7 and max(errs_C.values()) < 1e-7
                    print(f"{eps:<9.0e} | {err_A:<10.2e} | {errs_C['[]']:<10.2e} | {errs_C['[0]']:<10.2e} | {errs_C['[0, 2]']:<10.2e} | {errs_C['[0, 1, 2]']:<10.2e}")

                A_hat = jac_f(x, u)
                print("\n=== Résidus de linéarisation de Taylor r(eta) ===")
                print(f"{'eta [rad]':<10} | {'r(eta) [m]':<14} | {'r(eta) / eta^2':<14}")
                for eta in [1e-3, 1e-2, 1e-1]:
                    dx = np.array([0., 0., 0., eta])
                    res = np.linalg.norm((f(x + dx, u) - f(x, u) - A_hat @ dx)[:2])
                    print(f"{eta:<10.0e} | {res:<14.6e} | {res / eta**2:<14.4f}")
                print(f"Coefficient théorique du terme quadratique (1/2)·dt·v : {0.5 * DT * x[2]:.4f} m/rad^2")

            elif args.partie == 4:
                j = reference(generer_bruits(args.graine))
                e = ekf(j)
                n = len(j['t'])
                asym_max = float(np.max(np.abs(e['P'] - e['P'].transpose(0, 2, 1))))
                vp_min = float(np.linalg.eigvalsh(e['P']).min())
                assert e['x'].shape == (n, 4) and e['P'].shape == (n, 4, 4)
                assert asym_max < 1e-12 and vp_min > -1e-10
                print(f"Vérification P : dim(x)={e['x'].shape}, dim(P)={e['P'].shape} | asymétrie max = {asym_max:.2e} | VP min = {vp_min:.2e} >= 0")

                dr = estime(j)
                fixes = positions_balises(j)
                afficher(j, dr=dr, filtre=e, fixes=fixes)

                t = j['t']
                P = e['P']
                t_bal = t[[k for k, ids_k in enumerate(j['ids']) if len(ids_k) == 3]]
                fig_cov, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, layout='constrained')
                axes[0].plot(t, P[:, 0, 3], label=r'$\Gamma_{p_x, \theta}$', color=COLORS['ekf'])
                axes[0].plot(t, P[:, 1, 3], label=r'$\Gamma_{p_y, \theta}$', color=COLORS['goal'])
                axes[0].set_ylabel("Covariances croisées [m·rad]")

                err_cap_deg = np.rad2deg(angle_diff(e['x'][:, 3], j['real'][:, 3]))
                axes[1].plot(t, err_cap_deg, label="Erreur de cap EKF [deg]", color=COLORS['dr'])
                axes[1].set_ylabel("Erreur cap [deg]")
                axes[1].set_xlabel("Temps [s]")

                for ax in axes:
                    ax.axvspan(1., 12., color='#D9B45B', alpha=0.15, label='Phase rectiligne étudiée (1–12 s)')
                    for idx_b, tb in enumerate(t_bal):
                        ax.axvline(tb, color='#555555', alpha=0.45, ls=':',
                                   label='Acquisitions 1 Hz' if idx_b == 0 else None)
                    ax.grid(alpha=0.2)
                    ax.legend()

                # Analyse : effet des distances sur le cap (ligne theta du gain de Kalman), phase 1 s <= t <= 12 s
                dth_acq, dth_autres, K_t5 = [], [], None
                for k in range(1, n):
                    x_pr, P_pr = predire(e['x'][k - 1], P[k - 1], j['u'][k - 1])
                    ids_k = j['ids'][k]
                    C_k = jac_g(x_pr, ids_k)
                    R_k = np.diag(np.concatenate(([SIGMA_V**2], [SIGMA_R**2] * len(ids_k))))
                    K_k = np.linalg.solve(C_k @ P_pr @ C_k.T + R_k, C_k @ P_pr).T
                    if 10 <= k <= 120:
                        (dth_acq if len(ids_k) == 3 else dth_autres).append(abs(float(angle_diff(e['x'][k, 3], x_pr[3]))))
                    if k == 50:
                        K_t5 = K_k[3]
                print("\n[Analyse Partie 4 — Effet des distances sur le cap, phase rectiligne 1 s <= t <= 12 s]")
                print(f"Pic de Gamma_py,theta : {P[:, 1, 3].max():.4f} m·rad à t = {t[P[:, 1, 3].argmax()]:.1f} s")
                print(f"Pic de Gamma_px,theta : {P[:, 0, 3].max():.4f} m·rad à t = {t[P[:, 0, 3].argmax()]:.1f} s")
                print(f"Ligne theta du gain K à t = 5.0 s [vitesse, r0, r1, r2] : {np.round(K_t5, 4)}")
                print(f"Correction moyenne |delta theta| aux {len(dth_acq)} dates 1 Hz : {np.rad2deg(np.mean(dth_acq)):.3f} deg")
                print(f"Correction moyenne |delta theta| aux {len(dth_autres)} autres dates (vitesse seule) : {np.rad2deg(np.mean(dth_autres)):.4f} deg")

            elif args.partie == 5:
                b = generer_bruits(args.graine)
                j = reference(b)
                comp = comparer(j, estime(j), ekf(j), positions_balises(j))
                print(f"=== Comparaison sur mêmes données (graine {args.graine}) ===")
                print(f"{'Sous-ensemble de dates':<26} | {'RMSE Estime [m]':<16} | {'RMSE EKF [m]':<14} | {'RMSE Trilat. [m]':<16}")
                print("-" * 81)
                print(f"{'Toutes les dates (10 Hz)':<26} | {comp['tous']['estime']:<16.4f} | {comp['tous']['ekf']:<14.4f} | {'N/A (1 Hz seul)':<16}")
                print(f"{'Dates avec balises (1 Hz)':<26} | {comp['balises']['estime']:<16.4f} | {comp['balises']['ekf']:<14.4f} | {comp['balises']['trilat']:<16.4f}")

                print(f"\n=== Navigation en boucle fermée et vérification des seuils (graine {args.graine}) ===")
                print(f"{'Méthode':<8} | {'RMSE [0,30]s':<13} | {'Err. finale':<12} | {'Dist. WP1':<10} | {'Dist. WP2':<10} | {'Temps':<6} | {'Déclarée':<9} | {'Passages':<9} | {'Succès':<7}")
                print("-" * 107)
                for mode, nom in [('estime', 'Estime'), ('ekf', 'EKF')]:
                    nav, e = naviguer(mode, b)
                    ev = evaluer(nav, e)
                    d_wps = [np.linalg.norm(nav['real'][k_c, :2] - GOALS[idx_w]) for idx_w, k_c in nav['crossings']]
                    d1_str = f"{d_wps[0]:.4f} m" if len(d_wps) > 0 else "N/A"
                    d2_str = f"{d_wps[1]:.4f} m" if len(d_wps) > 1 else "N/A"
                    print(f"{nom:<8} | {ev['rmse']:<13.4f} | {ev['erreur_finale']:<12.4f} | {d1_str:<10} | {d2_str:<10} | {ev['temps']:<6.1f} | {str(ev['declare']):<9} | {str(ev['passages']):<9} | {str(ev['succes']):<7}")
                    afficher(nav, dr=e if mode == 'estime' else None,
                             filtre=e if mode == 'ekf' else None,
                             fixes=positions_balises(nav) if mode == 'ekf' else None)

            else:
                b = generer_bruits(args.graine)
                j_orig = reference(b)
                ids_orig_30 = j_orig['ids'][300].copy()
                j_coup = retirer_distances(j_orig, DROPOUT)
                assert len(j_orig['ids'][300]) == 3 and np.array_equal(j_orig['ids'][300], ids_orig_30)
                assert len(j_coup['ids'][300]) == 0 and len(j_coup['ids'][320]) == 3
                j_ref6 = reference(b)
                inchange = (all(np.array_equal(j_orig[c], j_ref6[c]) for c in ['t', 'real', 'u', 'target'])
                            and all(np.array_equal(a_, b_) for a_, b_ in zip(j_orig['y'], j_ref6['y']))
                            and all(np.array_equal(a_, b_) for a_, b_ in zip(j_orig['ids'], j_ref6['ids'])))
                indep = not any(np.shares_memory(j_coup[c], j_orig[c]) for c in ['t', 'real', 'u', 'target'])
                conserve = (all(np.array_equal(j_coup[c], j_orig[c]) for c in ['t', 'real', 'u', 'target'])
                            and all(a_[0] == b_[0] for a_, b_ in zip(j_coup['y'], j_orig['y'])))
                t_avant = [tk for tk, i_k in zip(j_orig['t'], j_orig['ids']) if len(i_k) == 3 and DROPOUT[0] <= tk < DROPOUT[1]]
                t_apres = [tk for tk, i_k in zip(j_coup['t'], j_coup['ids']) if len(i_k) == 3 and DROPOUT[0] <= tk < DROPOUT[1]]
                t_reprise = next(tk for tk, i_k in zip(j_coup['t'], j_coup['ids']) if tk >= DROPOUT[1] and len(i_k) == 3)
                t_derniere = max(tk for tk, i_k in zip(j_coup['t'], j_coup['ids']) if tk < DROPOUT[0] and len(i_k) == 3)
                assert inchange and indep and conserve and not t_apres and abs(t_reprise - DROPOUT[1]) < 1e-9
                print("[Vérification de retirer_distances (coupure [25,32[)]")
                print(f"Journal original inchangé : {inchange} | copie indépendante (mémoire non partagée) : {indep}")
                print(f"Dates, commandes, vitesse et trajectoire réelle préservées : {conserve}")
                print(f"Acquisitions de distances dans [25,32[ : {len(t_avant)} dans l'original -> {len(t_apres)} dans la copie")
                print(f"Dernière acquisition avant la coupure : t = {t_derniere:.1f} s | première après : t = {t_reprise:.1f} s (attendu : {DROPOUT[1]:.1f} s)")
                print()

                experience_coupure(b)
                lignes = campagne(range(10), [None, DROPOUT, (18., 32.)])
                print("\n=== Synthèse de la campagne (graines 0 à 9) ===")
                print(f"{'Intervalle coupure':<20} | {'Succès':<10} | {'RMSE médiane [0,30]s':<21}")
                print("-" * 57)
                for intervalle in [None, DROPOUT, (18., 32.)]:
                    cas = [r for r in lignes if r['intervalle'] == intervalle]
                    print(f"{str(intervalle):<20} | {sum(r['succes'] for r in cas):>2} / {len(cas):<5} | {np.median([r['rmse'] for r in cas]):<21.4f}")

                print("\n[Détail par graine pour analyse des cas atypiques]")
                for intervalle in [None, DROPOUT, (18., 32.)]:
                    cas = [r for r in lignes if r['intervalle'] == intervalle]
                    echecs = [r['graine'] for r in cas if not r['succes']]
                    print(f"Coupure {str(intervalle):<12} -> Graines en échec : {echecs if echecs else 'Aucune'}")
                    for r in cas:
                        if r['succes']:
                            continue
                        crit = [txt for txt, ok in [("arrivée non déclarée", r['declare']),
                                                    ("passage(s) hors tolérance", r['passages']),
                                                    ("distance finale > 0,60 m", r['erreur_finale'] <= FINAL_TOL)] if not ok]
                        nav_f, _ = naviguer('ekf', generer_bruits(r['graine']), intervalle)
                        d_f = [np.linalg.norm(nav_f['real'][k_c, :2] - GOALS[idx_w]) for idx_w, k_c in nav_f['crossings']]
                        print(f"   graine {r['graine']} : critère(s) en échec : {', '.join(crit)}")
                        print(f"   dist. réelles aux points quittés : {np.round(d_f, 3)} m (seuil {WP_TOL} m) | dist. finale : {r['erreur_finale']:.4f} m")
        except NotImplementedError as exc:
            parser.exit(2, str(exc)+'\n')
    figures = [plt.figure(n) for n in plt.get_fignums()]
    if figures:
        args.sortie.mkdir(parents=True, exist_ok=True)
        for k, fig in enumerate(figures, 1):
            fig.savefig(args.sortie/f'partie_{args.partie:02d}_{k:02d}.png', dpi=150, bbox_inches='tight')
    if args.sans_affichage: plt.close('all')
    else: plt.show()


if __name__ == '__main__':
    main()