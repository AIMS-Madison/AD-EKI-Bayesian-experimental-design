"""One stochastic AD-EKI update for vector parameters and observations."""

import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.linalg import cho_solve, solve_triangular


def draw_samples(key, n_outer, n_inner, n_params=1, n_obs=1):
    """Draw standard normals for M observations and J members per observation.

    For p parameters and q observations the shapes are (M, p), (M, q),
    (M, J, p), and (M, J, q). The last axis is present even for p or q = 1.
    To use another prior, transform both theta and prior before calling ad_eki.
    """
    if n_outer < 1 or n_inner < 2 or n_params < 1 or n_obs < 1:
        raise ValueError("Use positive dimensions and at least two ensemble members.")
    k1, k2, k3, k4 = random.split(key, 4)
    theta = random.normal(k1, (n_outer, n_params))
    z_obs = random.normal(k2, (n_outer, n_obs))
    prior = random.normal(k3, (n_outer, n_inner, n_params))
    z_eki = random.normal(k4, (n_outer, n_inner, n_obs))
    return theta, z_obs, prior, z_eki


def _noise_factor(sigma, q):
    """Return L such that the observation noise covariance is L @ L.T."""
    sigma = jnp.asarray(sigma)
    if sigma.ndim == 0 or sigma.shape == (q,):
        return sigma * jnp.eye(q)
    if sigma.shape == (q, q):
        return sigma
    raise ValueError("sigma must be a scalar, q standard deviations, or a q x q factor.")


def eki_step(prior, g, y, z_eki, sigma):
    """Update J members using independently perturbed observations (Eqs. 7–8)."""
    J = prior.shape[0]
    theta = prior.reshape(J, -1)
    g = g.reshape(J, -1)
    L = _noise_factor(sigma, g.shape[1])
    x = theta - theta.mean(axis=0)
    u = g - g.mean(axis=0)
    cov_theta_g = x.T @ u / (J - 1)
    cov_gg = u.T @ u / (J - 1)
    gain = jnp.linalg.solve(cov_gg + L @ L.T, cov_theta_g.T).T
    residual = y + z_eki.reshape(g.shape) @ L.T - g
    return (theta + residual @ gain.T).reshape(prior.shape)


def _full_kl(x0, x1, delta, ridge):
    """Compute Gaussian KL for covariances x.T @ x + ridge * I."""
    J, p = x0.shape
    if J > p:
        eye = jnp.eye(p)
        L0 = jnp.linalg.cholesky(x0.T @ x0 + ridge * eye)
        L1 = jnp.linalg.cholesky(x1.T @ x1 + ridge * eye)
        # Squared norm gives the trace term plus the mean shift.
        B = jnp.column_stack((L1, delta))
        quadratic = jnp.sum(solve_triangular(L0, B, lower=True)**2) - p
    else:
        # A Householder reflection maps the constant direction to the last row.
        # Drop that zero row without changing x.T @ x (the rows sum to zero).
        scale = 1 + jnp.sqrt(J)
        x0 = x0[:-1] - x0[-1] / scale
        x1 = x1[:-1] - x1[-1] / scale
        # Work with (J - 1) x (J - 1) Gram matrices instead of p x p covariances.
        # The common ridge contribution cancels in the log determinant ratio.
        eye = jnp.eye(J - 1)
        L0 = jnp.linalg.cholesky(x0 @ x0.T + ridge * eye)
        L1 = jnp.linalg.cholesky(x1 @ x1.T + ridge * eye)
        # Woodbury in least-squares form avoids subtracting two large terms.
        B = jnp.column_stack((x1.T, delta))
        W = cho_solve((L0, True), x0 @ B)
        quadratic = jnp.sum(W**2) + jnp.sum((B - x0.T @ W)**2) / ridge
        quadratic -= jnp.sum(solve_triangular(L0, x0, lower=True)**2)

    log_ratio = jnp.sum(jnp.log(jnp.diag(L0)) - jnp.log(jnp.diag(L1)))
    return 0.5 * quadratic + log_ratio


def ensemble_kl(prior, posterior, kl_mode="regularized", ridge=None):
    """Compute KL(posterior || prior) from ensemble means and covariances.

    By default add 1e-4 I to both covariances when J <= p, otherwise use
    the sample covariances unchanged. A positive ridge overrides this rule.
    The diagonal option sums the marginal KLs and ignores correlations.
    """
    J = prior.shape[0]
    prior = prior.reshape(J, -1)
    posterior = posterior.reshape(J, -1)
    p = prior.shape[1]
    delta = posterior.mean(axis=0) - prior.mean(axis=0)
    x0 = (prior - prior.mean(axis=0)) / jnp.sqrt(J - 1)
    x1 = (posterior - posterior.mean(axis=0)) / jnp.sqrt(J - 1)

    if kl_mode == "diagonal":
        floor = jnp.finfo(x0.dtype).eps
        var0 = jnp.maximum(jnp.sum(x0**2, axis=0), floor)
        var1 = jnp.maximum(jnp.sum(x1**2, axis=0), floor)
        ratio = var1 / var0
        return 0.5 * jnp.sum(ratio - 1 - jnp.log(ratio) + delta**2 / var0)

    if kl_mode != "regularized":
        raise ValueError("kl_mode must be 'regularized' or 'diagonal'.")
    if ridge is None:
        ridge = 1e-4 if J <= p else 0.0
    if ridge < 0 or (J <= p and ridge == 0):
        raise ValueError("ridge must be nonnegative and strictly positive when J <= p.")
    return _full_kl(x0, x1, delta, ridge)


def estimate_eig(d, forward, samples, sigma, kl_mode="regularized", ridge=None):
    """Average the KL estimates over the outer samples at design d (Eq. 14)."""
    def single_kl(theta, z_obs, prior, z_eki):
        # Both the observation and ensemble predictions depend on d.
        L = _noise_factor(sigma, z_obs.size)
        y = jnp.atleast_1d(forward(theta, d)) + L @ z_obs
        g = jax.vmap(forward, in_axes=(0, None))(prior, d)
        posterior = eki_step(prior, g, y, z_eki, L)
        return ensemble_kl(prior, posterior, kl_mode, ridge)

    return jax.vmap(single_kl)(*samples).mean()


def ad_eki(d_grid, forward, samples, sigma, kl_mode="regularized", ridge=None):
    """Return EIG estimates and gradients on a grid of scalar or vector designs.

    forward(theta, d) maps one parameter vector to a scalar or a vector.
    sigma is a noise standard deviation, a vector of standard deviations,
    or a factor L for correlated noise with covariance L @ L.T.
    See ensemble_kl for the covariance options.
    """
    def eig(d):
        return estimate_eig(d, forward, samples, sigma, kl_mode, ridge)

    return jax.vmap(jax.value_and_grad(eig))(d_grid)
