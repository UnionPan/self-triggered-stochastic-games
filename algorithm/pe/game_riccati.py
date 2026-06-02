import numpy as np
import scipy.linalg as la


def solve_isaacs_care(A, B1, R1, B2, R2, Q, max_iters=100, tol=1e-6, eps: float = 1e-3):
    """
    Solve the Isaacs algebraic Riccati equation for a zero-sum LQ game:
      A^T P + P A - P B1 R1^{-1} B1^T P + P B2 R2^{-1} B2^T P + Q = 0

    Uses stabilized iteration with better initial guess and damping.
    """
    R1_inv = np.linalg.inv(R1)
    R2_inv = np.linalg.inv(R2)

    # Better initial guess: small positive matrix scaled by Q
    P = 0.1 * Q

    for it in range(max_iters):
        # Compute closed-loop with both controls
        Acl = A - B1 @ R1_inv @ B1.T @ P + B2 @ R2_inv @ B2.T @ P

        # Check if Acl is stable; if not, add stabilization
        eigs = np.linalg.eigvals(Acl)
        if np.any(eigs.real >= -eps):
            # Add stabilization only to unstable modes
            Acl = Acl - eps * np.eye(A.shape[0])

        residual = A.T @ P + P @ A - P @ B1 @ R1_inv @ B1.T @ P + P @ B2 @ R2_inv @ B2.T @ P + Q
        res_norm = np.linalg.norm(residual, ord='fro')

        if res_norm < tol:
            break

        # Newton step with damping to prevent divergence
        try:
            Delta = la.solve_continuous_lyapunov(Acl.T, -residual)
            # Damp the update if Delta is too large
            delta_norm = np.linalg.norm(Delta, ord='fro')
            P_norm = np.linalg.norm(P, ord='fro')
            if delta_norm > 2.0 * max(P_norm, 1.0):
                # Reduce step size
                Delta = Delta * (2.0 * max(P_norm, 1.0) / delta_norm)
            P = P + 0.5 * Delta  # Use half-step for stability
        except np.linalg.LinAlgError:
            # If Lyapunov solve fails, stop
            break

    return P


def compute_game_riccati(q_weights, qv, r1, r2):
    """
    Build relative double-integrator game matrices and solve Isaacs CARE.

    q_weights: (qx, qy, qxy) for position block of Q. Velocity block weighted by qv * I.
    """
    qx, qy, qxy = q_weights
    Qp = np.array([[qx, qxy], [qxy, qy]], dtype=float)
    Qv = qv * np.eye(2)
    Q = la.block_diag(Qp, Qv)

    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=float)
    B1 = np.array([[0, 0],
                   [0, 0],
                   [1, 0],
                   [0, 1]], dtype=float)
    B2 = np.array([[0, 0],
                   [0, 0],
                   [-1, 0],
                   [0, -1]], dtype=float)  # u2 opposes u1 in relative dynamics

    R1 = r1 * np.eye(2)
    R2 = r2 * np.eye(2)

    return solve_isaacs_care(A, B1, R1, B2, R2, Q)
